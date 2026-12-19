[Guide](README.md) · [← Prefix sharing](03-prefix.md) · 4 of 5 · [Next → Verification](05-verification.md)

# Can a new prompt join a streaming batch?

A static batch holds a group together until the longest job finishes.
**Continuous batching** rebuilds the group at each step. A completed row can
leave and a new one can join while a neighbor is still decoding. Scheduling
chooses the chunks. Packing executes them efficiently, preserving each
request's positions, history and output stream.

## Predict a mixed step

Start A with prompt `[1, 2]` and four outputs, B with `[3]` and one output.
After tick 1, B has finished. Submit C with prompt `[4, 5, 6, 7]` and two
outputs. The input budget is four tokens.

| Tick | Packed inputs in request order | Local positions | Emits |
| --- | --- | --- | --- |
| 1 | A's 1, 2 · B's 3 | [0, 1] · [0] | A, B |
| 2 | A's pending token · C's 4, 5, 6 | [2] · [0, 1, 2] | A |
| 3 | A's pending token · C's 7 | [3] · [3] | A, C |
| 4 | A's pending token · C's pending token | [4] · [4] | A, C |

At tick 2 the packed hidden tensor has shape `[1, 4, 16]`. A occupies
column 0. C occupies columns 1 through 3. C's first query must never see A's
key, even though the key appears earlier in the packed tensor.

## Annotated code tour

1. [Engine.step](../runtime/engine.py#L95-L132) admits, selects and builds a
   list of `[1, T_i]` tensors plus an equally ordered list of caches. The next
   call can have completely different members. An emitted ID identifies a
   request even if its row moves.
2. [DecoderLM.forward_batch](../model/layers.py#L182-L198) rejects duplicate
   cache objects. Each row gets positions starting at its own cache length.
   The model concatenates tokens for one embedding lookup and passes the
   original chunk lengths into each block.
3. [DecoderBlock.forward_packed](../model/layers.py#L77-L79) and
   [GQA.forward_packed](../model/attention.py#L84-L94) share projections and
   feed-forward work. Follow `start` and `end` through the attention loop.
   The split before [attention](../model/attention.py#L34-L64) is what
   isolates histories. RoPE positions come from the row, independently of
   the packed offset.
4. [Last logits and rollback](../model/layers.py#L199-L208) use
   `cumsum(lengths) - 1`. For `[1, 3]` the answer is `[0, 3]`. If a later
   row fails, every prepared cache must return to its own starting length.
5. [Emission](../runtime/engine.py#L133-L148) zips outputs back to the
   selected requests. A logit for C's partial prefill exists but the engine
   discards it. Sampling uses each request's own generator.

## Rebuild and run

[batching.py](batching.py) replaces the scheduler's per-job forward loop.
Project the concatenated states, slice Q/K/V for each cache, call the
decoder's single-request attention, concatenate again and select the last
columns. It uses the decoder's existing math and implements the packing
itself. The small demo assumes valid inputs and omits the engine's failure
rollback.

```sh
python -m learning.batching
python -m unittest discover -s tests -p test_learning.py -k test_batching -v
```

Check the tick-2 tuple for C. Its length is 3 and emitted token is `None`.
Each complete output is checked against independent uncached decoding.
**Try it** with `budget=3`. Predict whether C's first output moves, then trace
which columns still belong to A.

## Check your understanding

1. If A needs 20 more decode ticks and B finishes now, when can C occupy B's slot?
2. Given cache lengths `[6, 0, 2]` and chunk sizes `[1, 3, 2]`, what are the local positions and packed last-column indices?
3. Why is a single lower-triangular mask over concatenated tokens unsafe?
4. What observable behavior changes if all requests draw from one random number generator?
5. How can admitting more prompt tokens improve throughput yet worsen a streaming user's experience?

[Compare answers](answers.md#continuous-batching)

## Find the bug

Use the [exercise workflow](README.md#find-the-bug) and [batching cases](../tests/test_serving.py#L132-L163).

| ID | Branch | Symptom and investigation |
| --- | --- | --- |
| B1 | [`exercise/b1`](https://github.com/jtang25/nano-vllm/tree/exercise/b1) | A short arrival misses a mixed batch despite spare budget. Trace the candidates with chunking disabled. |
| B2 | [`exercise/b2`](https://github.com/jtang25/nano-vllm/tree/exercise/b2) | A late request produces different seeded samples when served beside another job. Check which state is private to each row. |
| B3 | [`exercise/b3`](https://github.com/jtang25/nano-vllm/tree/exercise/b3) | An invalid second row leaves fewer free blocks. Compare each row's logical length and reservations before and after the failed call. |

[Next → Score several possible future tokens in one pass](05-verification.md)
