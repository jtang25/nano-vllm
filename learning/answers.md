# Concept answers

Use these after predicting a trace and running the corresponding experiment.
The numbers match the questions in each lesson.

## Scheduler

[Back to the scheduler questions](01-scheduler.md#check-your-understanding)

1. A request that fits now can still grow. Charging its upper bound at
   admission protects the ability to finish all admitted jobs without
   preemption. This can leave capacity unused when jobs stop early or
   share pages. The engine even budgets space for the last emitted token,
   which may never enter the cache.
2. Credit is `ceil((5 + 4) / 4) = 3` blocks. The prompt needs
   `ceil(5 / 4) = 2`. The remaining three slots of its second page can hold
   generated tokens.
3. Yes. On tick 1 both A and B are admitted. A consumes the entire input
   budget. B has a cache object and charged credit, but its table is empty
   because no forward pass has written K/V for B.
4. The admission loop breaks at the first job that cannot fit, even with
   another slot available. FIFO protects arrival order. This head-of-line
   blocking can leave usable space idle. Letting smaller jobs bypass the
   head could keep a large request waiting indefinitely.
5. Prioritizing decode can shorten gaps between tokens for clients already
   streaming. Under a tight input budget, new prompts may wait longer for
   their first token. Measure time to first token and inter-token latency
   separately, including their high percentiles.

## Paged KV

[Back to the allocator questions](02-pages.md#check-your-understanding)

1. `divmod(9, 4) = (2, 1)`. Logical page 2 maps to physical page 9.
   Read offset 1. The RoPE position is still 9, by coincidence equal to
   the physical ID in this example.
2. `2 (K and V) × 2 layers × 2 KV heads × 2 slots × 4 channels × 4 bytes`
   gives **256 bytes per page**. Multiple query heads can reuse a KV
   head without multiplying this storage.
3. Each token accounts for 128 bytes. Five tokens use **640 live bytes**.
   Three assigned pages occupy **768 bytes**. The six-page backing pool
   reserves **1,536 bytes**. These counts exclude metadata and temporary
   attention tensors.
4. Only the first logical page remains, covering positions 0 through 3.
   Returning the other page suffices for numerical correctness if all
   reads respect the live length and new writes initialize slots before
   access. Data sanitization is a separate security concern.
5. The caller has no IDs to return if allocation raises before handing any
   back. A partial allocation can strand a page outside the request's
   table, shrinking capacity permanently. Check capacity before mutation
   or explicitly undo all partial changes.

## Prefix sharing

[Back to the prefix questions](03-prefix.md#check-your-understanding)

1. The same suffix can follow different histories. Earlier attention layers
   and positional encoding make the resulting K/V history-dependent. A
   safe key must identify the full prefix and its model and position
   context. Here the store belongs to one engine and positions start at 0.
2. The child's logical length bounds attention. At length 3 only slots 0
   through 2 are live. Before writing slot 3, the child must obtain a
   private copy if another owner still holds that page.
3. Two more pages. The writer needs a private copy for position 3, then a
   fresh page for positions 4 and 5. Checking only the growth in logical
   table length would miss the copy.
4. After both close, the child is the sole owner. It can write the tail
   in place. When the last owner releases a page, the page returns to
   the free list.
5. A page referenced by three requests appears in three tables but exists
   physically once. Conversely, an idle snapshot can keep pages alive
   after every request finishes. Count distinct owned IDs across the
   pool to measure assigned physical storage.

## Continuous batching

[Back to the batching questions](04-batching.md#check-your-understanding)

1. C can be admitted at the start of the next tick if it is eligible
   under FIFO, slot and block limits. Whether it actually runs that tick
   also depends on the input budget and selection order.
2. The three position vectors are `[6]`, `[0, 1, 2]` and `[2, 3]`.
   Packed ends are `[1, 4, 6]` exclusive, so the selected columns are
   `[0, 3, 5]`.
3. A lower triangle permits every earlier column. A later request could
   attend to all preceding requests. Separate attention calls or a
   block-diagonal causal mask with the correct cached offsets are needed.
4. A neighbor that joins or leaves changes the order of random draws.
   The same prompt and seed can produce different samples despite
   identical logits. A private generator advances with its own request.
5. More prompt work per step can improve utilization and reduce the
   number of dispatches. Each step can take longer, and a waiting decode
   may get no work in that step. Track output tokens per second alongside
   per-request latency under the same arrival pattern.

## Speculative verification

[Back to the verification questions](05-verification.md#check-your-understanding)

1. Prefill already predicts guess 1. Consuming guesses 1, 2 and 3 predicts
   guesses 2 and 3 and a possible bonus. Each prediction is valid only if
   the history up to that point survives verification.
2. The forward pass temporarily reaches `8 + 4 = 12`. Two accepted
   guesses leave `8 + 2 = 10` cached. The correction brings the visible
   history to 11 and is pending for the next pass.
3. Stop on an accepted EOS or when the last accepted token consumes the
   remaining output budget. A bonus in either case would violate the
   request's stopping condition.
4. The draft is `[0, 0, 1]`. Accept with probability 0.6. Conditional on
   rejection the residual is `[0.1, 0.3, 0] / 0.4 = [0.25, 0.75, 0]`.
   Multiplying by 0.4 and adding accepted mass recovers the target.
5. Serial draft calls, longer target rows, cache traffic and rollback can
   outweigh fewer target calls. Compare end-to-end time and time per
   generated token at the same workload and output quality. Record draft
   time, target calls, accepted tokens per round and rejected work to
   explain the result. Greedy runs should match token for token. Sampled
   runs should preserve the target distribution, even if random draws
   differ.

[Return to the guide](README.md)
