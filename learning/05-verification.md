[Guide](README.md) · [← Continuous batching](04-batching.md) · 5 of 5

# How much of a draft can the target keep?

The target normally consumes one pending token to predict the next one.
Suppose a cheaper **proposer** guesses three tokens. A causal forward pass
can score all three at once. The first disagreement invalidates every later
guess because those later logits were conditioned on the wrong history.

Here speculation runs on a fixed input batch in
[speculative_batch.py](../runtime/speculative_batch.py). It shares the model
and cache machinery from earlier lessons. The continuous `Engine.step`
loop runs separately.

## Predict a rejection

Prompt length is 3. The proposer offers `[a, b, c]`. The target's greedy
continuation starts `[a, x]`, where `x != b`.

| Logits | Conditioned on | What they decide |
| --- | --- | --- |
| Saved from prefill | prompt | accept a |
| Verification row 0 | prompt, a | reject b and emit x |
| Verification row 1 | prompt, a, b | discard |
| Verification row 2 | prompt, a, b, c | discard |

The pass briefly extends the cache to length 6. Roll back to **4**. The
history now has length **5**. The correction `x` is pending. If the next
draft is `[d, e]`, the target input is `[x, d, e]`. Its three rows score
`d`, `e` and a possible bonus respectively. This time the first row replaces
the saved prefill logits.

## Annotated code tour

1. [Proposal and Commit](../runtime/proposers.py#L12-L38) separate a guess
   from the decision about it. A [draft model](../runtime/proposers.py#L82-L115)
   can supply a distribution per guess. [N-gram lookup](../runtime/prompt_lookup.py#L41-L70)
   copies continuations from previous matches, can return no guesses, and
   represents a point mass with `None`.
2. [Target calls and prefill](../runtime/speculative_batch.py#L64-L104) keep
   caches, logits, random generators and pending tokens by request index.
   A row with neither a pending token nor a proposal needs no verification
   call this round. Other rows can still run.
3. [Alignment and acceptance](../runtime/speculative_batch.py#L106-L128)
   strip the pending row if present. Proposal 0 uses `next_logits`.
   Proposal `j > 0` uses `verified[j - 1]`. Using `verified[j]` leaks
   the very token being judged into its prediction.
4. [Rollback and bonus](../runtime/speculative_batch.py#L129-L144) truncate
   to `base + accepted` for each sequence. After full acceptance, the last
   logits buy one extra token if there is budget and no end-of-sequence
   (EOS) stop. With no guesses, the verifier can still emit one ordinary
   target token. [Draft commit](../runtime/proposers.py#L105-L115) aligns
   the draft cache and processes a continuing row's replacement.
5. [Sampling](../runtime/speculative_batch.py#L27-L46) uses a different
   rule from greedy matching. For target distribution `p`, draft distribution
   `q`, and proposed token `t` drawn from `q`, accept with probability
   `min(1, p[t]/q[t])`. On rejection draw from
   [normalized positive differences](../runtime/sampling.py#L47-L52),
   `max(p - q, 0)`. Accepted mass is `min(p, q)` at each token. The
   correction supplies exactly the missing target mass.

For example, take `p = [0.2, 0.8]` and `q = [0.6, 0.4]`. The accepted
mass is `[0.2, 0.4]`. Rejection happens with probability 0.4 and must
always produce token 1. Drawing from `p` again would give token 0 an extra
`0.4 × 0.2 = 0.08` of probability.

## Rebuild and run

[verification.py](verification.py) implements one row with a contiguous
target cache. Build `step` in three parts. Score the pending token plus
guesses, walk the aligned logits until a rejection or stop, then truncate
before emitting a correction or bonus. The demo scripts the guesses from an
uncached greedy answer to guarantee particular outcomes even with random
weights. This tests correctness and makes no speed claim.

```sh
python -m learning.verification
python -m unittest discover -s tests -p test_learning.py -k verification -v
```

| Round | Accepted | Emitted count | Cache length after rollback | Next pending? |
| --- | ---: | ---: | ---: | --- |
| Rejection at guess 2 | 1 | 2 | 4 | yes |
| Two correct guesses | 2 | 3 | 7 | yes |
| No guesses | 0 | 1 | 8 | yes |
| Last budgeted token accepted | 1 | 1 | 10 | no |

**Try it** by changing the first round to an empty list of guesses. Predict
which later scripted guesses now refer to the wrong position. Rebuild the
rest of the guesses from the new history. If the four rounds now finish
short, keep calling `step([])` while `verifier.remaining` is positive before
checking the final tokens.

## Check your understanding

1. Why does a pass over three proposals provide four usable predictions when combined with prefill?
2. For base length 8, four guesses and a rejection at zero-based offset 2, what are the temporary cache length, committed cache length and emitted history length? Assume no pending input and adequate budget.
3. When is a fully accepted, nonempty proposal ineligible for a bonus?
4. For deterministic lookup of token 2 and target probabilities `[0.1, 0.3, 0.6]`, what are the acceptance probability and rejection distribution?
5. Why might a draft with a high acceptance rate still increase latency? What would you measure?

[Compare answers](answers.md#speculative-verification)

## Find the bug

Use the [exercise workflow](README.md#find-the-bug) and [verification cases](../tests/test_serving.py#L164-L197).

| ID | Branch | Symptom and investigation |
| --- | --- | --- |
| V1 | [`exercise/v1`](https://github.com/jtang25/nano-vllm/tree/exercise/v1) | An identical draft and target generate beyond EOS. Check the transition from the acceptance loop to bonus selection. |
| V2 | [`exercise/v2`](https://github.com/jtang25/nano-vllm/tree/exercise/v2) | Two lookup misses produce the wrong second token. Trace the pending ID and identify which forward pass supplied the second prediction. |
| V3 | [`exercise/v3`](https://github.com/jtang25/nano-vllm/tree/exercise/v3) | A forced rejection still gives the rejected lookup token positive mass. Work out the categorical distribution before inspecting the code. |

## Put the five lessons together

For two requests with a common three-token prefix and different fourth tokens,
draw a tick with one decode and one new prompt. Mark who owns each page, the
positions used for RoPE, and the tokens that will be pending. Then sketch how
you would budget a three-token verification row and release rejected pages if
speculation were added to the scheduler. Which invariants from each lesson
would you test first?

[Return to the guide](README.md)
