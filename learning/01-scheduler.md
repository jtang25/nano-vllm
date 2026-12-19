[Guide](README.md) · 1 of 5 · [Next → Paged KV](02-pages.md)

# Who gets to run?

A decoder can process a prompt of 3 tokens followed by 2 generated tokens.
A server must decide whether promising those 2 tokens leaves room for anyone
else. A **request** contains a prompt, an output budget and the state needed to
resume it. One **tick** is one call to `Engine.step()`.

## Predict the first two ticks

Use a pool of four blocks, two tokens per block, two active slots and a
two-token work budget per tick. Submit in arrival order.

| Request | Prompt | Maximum new tokens | Block credit |
| --- | --- | ---: | ---: |
| A | 1 2 3 | 2 | 3 |
| B | 4 | 1 | 1 |
| C | 5 | 2 | 2 |

A credit reserves future capacity. An active slot holds a request across
ticks. The work budget counts token **inputs** and resets every tick. Draw
three columns for waiting requests, active requests and credits in use.
Can B be active without doing any work?

## Annotated code tour

1. [Request and submit](../runtime/engine.py#L13-L75) separate the original
   prompt length from the growing token list. Follow A through validation.
   Its credit is `ceil((3 + 2) / 2) = 3`. A zero-output request finishes here.
   Positive requests enter the FIFO queue without a cache.
2. [Admission](../runtime/engine.py#L95-L111) looks only at the queue head.
   The engine can evict pinned prefix snapshots before refusing admission.
   It charges A and B together, leaving C waiting. The new caches may still
   have empty block tables.
3. [Selection](../runtime/engine.py#L112-L129) starts the next slice at
   `request.cache.length`. Tick 1 spends both inputs on A. The default
   chunked policy permits that partial prompt. With chunking disabled, the
   first whole prompt can exceed the nominal work budget.
4. [Sampling and rotation](../runtime/engine.py#L130-L148) check whether the
   cache has caught up to all known tokens. A has processed 2 of 3, so the
   tick emits nothing. Rotation puts B first. Tick 2 finishes B and gives A
   its final prompt token. Both emit. Only one block of credit is now free.
5. [Finishing and cancellation](../runtime/engine.py#L77-L93) return resources
   once. A waiting job has no charged cache. Also inspect the
   [exception path](../runtime/engine.py#L149-L162) for a batch that fails
   after an earlier row finished.

## Rebuild and run

In [scheduler.py](scheduler.py), read `plan` as a policy and `step` as a state
transition. To rebuild it, start with two deques, charge credit on transfer,
then slice each active job at its processed length. Move each surviving job
you ran to the back. This version uses contiguous buffers, individual model
calls and greedy output with a fixed limit. It omits prefix eviction, EOS and
error recovery. The engine rotates the remaining deque by the number selected,
which can give a different order after completions.

```sh
python -m learning.scheduler
python -m unittest discover -s tests -p test_learning.py -k test_scheduler -v
```

Each tuple is `(name, inputs processed, token emitted or None)`. Look for
`[('A', 2, None)]` followed by B then A. Credits after each tick should be
`4, 3, 0, 2, 0`. **Try it** with five blocks. C should enter one tick earlier.
Explain why the server must keep stepping even when a tick emitted nothing.

## Check your understanding

1. Why reserve for the entire output allowance before the first forward pass?
2. For a prompt of 5, output budget 4 and block width 4, how much credit is required? How many pages hold the prompt alone?
3. Can an active request own no physical pages? Give a point in the trace.
4. If the head needs three free blocks and only two are free, can a one-block request behind it enter? What tradeoff does this create?
5. How could a preference for decode affect time to first token and time between output tokens?

[Compare answers](answers.md#scheduler)

## Find the bug

Use the [branch and test commands](README.md#find-the-bug) with each ID.
Start in [the scheduler cases](../tests/test_serving.py#L27-L55).

| ID | Branch | Symptom and investigation |
| --- | --- | --- |
| S1 | [`exercise/s1`](https://github.com/jtang25/nano-vllm/tree/exercise/s1) | Two short requests should emit together. Account for every slot in their last pages. |
| S2 | [`exercise/s2`](https://github.com/jtang25/nano-vllm/tree/exercise/s2) | Cancelling a queued job changes available capacity. Compare the credit ledger to the active set before and after cancel. |
| S3 | [`exercise/s3`](https://github.com/jtang25/nano-vllm/tree/exercise/s3) | A streaming request misses its next tick with decode priority enabled. Trace both the deque order and the candidate order. |

[Next → Replace the credit estimate with physical storage](02-pages.md)
