# From a decoder to a serving engine

Suppose A has just produced its first token. B arrives with a long prompt.
Can you start B now, keep A streaming, and give both the same answers they
would have received on their own?

Work through that question in five experiments. You already know attention.
Here the interesting state lives **between** calls to the model.

| Step | What to predict before running | CPU demo | Debug |
| --- | --- | --- | --- |
| [1 · Scheduler](01-scheduler.md) | Who runs next and who waits? | `python -m learning.scheduler` | S1–S3 |
| [2 · Paged KV allocator](02-pages.md) | Where does token 5 land? | `python -m learning.pages` | P1–P3 |
| [3 · Prefix sharing and copy-on-write](03-prefix.md) | Which bytes may two requests still share? | `python -m learning.prefix` | C1–C3 |
| [4 · Continuous batching](04-batching.md) | Which packed columns predict the next tokens? | `python -m learning.batching` | B1–B3 |
| [5 · Speculative verification](05-verification.md) | What survives a rejected draft? | `python -m learning.verification` | V1–V3 |

## Run on CPU

Use a fresh checkout or switch to `learning/serving` in an existing clone.
Run all commands from the repository root with Python 3.11 or 3.12.
The setup below uses a POSIX shell and the PyTorch CPU wheel index.

```sh
git clone --branch learning/serving https://github.com/jtang25/nano-vllm.git
cd nano-vllm
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m learning.scheduler
python -m unittest discover -s tests -p test_learning.py -v
python -m unittest discover -s tests -p test_serving.py -v
```

The first suite checks the five small implementations. The second checks the real
engine, model and storage paths. **Both should pass here.** After installing
PyTorch you can disconnect. Some PyTorch wheels print a warning about
missing NumPy. The lessons only use tensors and work without NumPy.

There are no checkpoints, datasets, tokenizers or GPU requirements.
[tiny.py](tiny.py) builds a seeded two-layer, width-16
decoder with 19 token IDs. Its uncached `greedy` function recomputes the entire
history at each step. Use that slow, independent answer to check an optimization.
Random weights make the words meaningless. The important results are token
agreement, logits, page ownership and the order of events.

## First, draw the boundary between output and memory

Read [the generation loop](../runtime/generation.py#L17-L45). With a prompt
`[a, b, c]`, the first forward pass (**prefill**) writes three sets of K/V per
layer. The last logits select `d`. The client now sees `[a, b, c, d]`, while
the cache holds only `[a, b, c]`. The next call (**decode**) consumes `d`
and predicts `e`. Call `d` **pending** until that call.

| After | Tokens known to the server | Cache length | Token sent to client |
| --- | --- | ---: | --- |
| First chunk of a split prompt | a b c | 2 | none |
| Final prompt chunk | a b c d | 3 | d |
| One decode | a b c d e | 4 | e |

For each lesson, predict the trace on paper, follow the annotated source links,
then run the small implementation and change one input. Each Python implementation has
fewer than 150 lines including its demo. Lessons 3 and 4 extend code you built
in lessons 2 and 1. The serving algorithms are written here using the existing
decoder as the numerical workload. The production code stays unchanged on
this branch. Save the [concept answers](answers.md) for your second pass.

## Find the bug

Each row in a lesson's exercise table names a separate Git branch. It starts
from the clean guide and changes one real implementation. Keep the
[regression tests](../tests/test_serving.py) intact. For example, to work on S1
in your own local branch, start with a clean working tree and run

```sh
git fetch origin
case_id=s1
git switch --no-track -c "solve/$case_id" "origin/exercise/$case_id"
python -m unittest discover -s tests -p test_serving.py -k "test_$case_id" -v
```

1. Expect **one failing test in the focused run**. Replace `s1` with the lower-case ID for any other
   exercise. If you have a single-branch clone, fetch the exercise refs with
   `git fetch origin 'refs/heads/exercise/*:refs/remotes/origin/exercise/*'`.
2. Read the test. Predict the first state transition that could explain the
   failure. Print that state immediately before and after the transition.
3. Fix the implementation, rerun the focused command and then run both suites
   above. Explain why a simpler input would have hidden the bug.
4. Commit your fix on your local solution branch before switching back.
   In the clean practice checkout, review the diff and run

   ```sh
   git diff
   git add -p -- model runtime storage
   git commit -m "Solve $case_id"
   git switch learning/serving
   ```

To see the reference fix after solving, run
`git diff "origin/exercise/$case_id" learning/serving -- model runtime storage`.
To revisit a saved solution use `git switch "solve/$case_id"` without `-c`.

The 15 exercise branches are intentionally broken. Keep them out of application
merges. [Begin with the scheduler →](01-scheduler.md)
