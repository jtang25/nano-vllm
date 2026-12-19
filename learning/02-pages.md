[Guide](README.md) · [← Scheduler](01-scheduler.md) · 2 of 5 · [Next → Prefix sharing](03-prefix.md)

# Where do the keys and values live?

Contiguous storage reserves every position up to the requested limit. With
paging, the pool reserves a fixed number of equal-size **physical blocks**
(pages). Each request keeps an ordered list of physical IDs, its **block
table**. Allocate more IDs as the history grows. RoPE still sees consecutive
logical token positions.

## Predict a fragmented write

Use two slots per page. A appends two tokens, B appends one, then A appends
three more. Assume the allocator hands out IDs starting at zero.

| A's logical position, zero-based | Logical page | Physical ID | Offset |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 2 | 1 | 2 | 0 |
| 3 | 1 | 2 | 1 |
| 4 | 2 | 3 | 0 |

Compute `logical, offset = divmod(position, width)`, then
`physical = table[logical]`. B owns page 1. Reading A's five tokens directly
from consecutive physical addresses would read B's history.

## Annotated code tour

1. [BlockPool](../storage/paged_cache.py#L7-L53) preallocates separate K and V
   tensors shaped `[layers, blocks, KV heads, width, head dim]`. The free
   stack starts reversed. Allocation checks the **entire** demand before
   popping IDs. Each owner is a cache object.
2. [DecoderLM._prepare_cache](../model/layers.py#L122-L146) checks all layer
   lengths agree before processing a chunk. [PagedCache.reserve](../storage/paged_cache.py#L79-L99)
   takes an exclusive end position. Ignore shared pages until lesson 3.
   Moving from length 2 to 5 needs two extra IDs at width 2.
3. [PagedLayer.append](../storage/paged_cache.py#L146-L163) copies a span until
   the next page boundary, then advances the source offset. All layers use
   the same IDs, each writing its own slice. Follow the three-token append
   through two iterations with counts 2 and 1.
4. [PagedLayer.attend](../storage/paged_cache.py#L165-L206) reads a bounded
   group of pages in table order. It masks future positions and clips the
   last page to its live length. When the running maximum increases, the old
   weighted sum and denominator are both rescaled by `exp(old_max - new_max)`.
   This gives one softmax over the history. Averaging per-page softmax
   results would weight a nearly irrelevant page too heavily.
5. [Truncate and close](../storage/paged_cache.py#L114-L138) return whole
   pages. Rolling A back to length 2 returns IDs 2 and 3. A stale value can
   remain in a free slot safely as long as no query can read it.

## Rebuild and run

[pages.py](pages.py) stores K and V together, implements the free list and
block table, and passes a small `Layer.append` adapter to the decoder's normal
attention. Start by implementing `take` and `drop`. Next map one token at a
time and gather in logical order. This dense gather makes a convenient
correctness check but materializes the whole history on each call. The real
attention path above avoids that cost.

```sh
python -m learning.pages
python -m unittest discover -s tests -p test_learning.py -k test_pages -v
```

Expect A's table to be `[0, 2, 3]`, then `[0]` after rollback. The demo
compares all three new logit rows with an uncached pass. **Try it** with
width 3. Before running, work out which append now starts inside a page.

## Check your understanding

1. For width 4, table `[7, 2, 9]` and position 9, which physical page and slot are read?
2. How many bytes does a width-2 page occupy for our two-layer model with two KV heads, head dimension 4 and FP32 K/V?
3. With six such pages in the pool and only A's five tokens alive, what are the live, assigned and reserved bytes?
4. A length-7 cache rolls back to length 4 at width 4. Which pages remain and must released data be zeroed for numerical correctness?
5. Why must a failed multi-page allocation leave the free list and owner map unchanged?

[Compare answers](answers.md#paged-kv)

## Find the bug

Use the [exercise workflow](README.md#find-the-bug) and [allocator cases](../tests/test_serving.py#L56-L94).

| ID | Branch | Symptom and investigation |
| --- | --- | --- |
| P1 | [`exercise/p1`](https://github.com/jtang25/nano-vllm/tree/exercise/p1) | Rolling back one token leaves no free page. Draw the retained half-open token interval. |
| P2 | [`exercise/p2`](https://github.com/jtang25/nano-vllm/tree/exercise/p2) | A failed append makes the next smaller append impossible. Compare free IDs, owners and the cache table around the exception. |
| P3 | [`exercise/p3`](https://github.com/jtang25/nano-vllm/tree/exercise/p3) | A reuses storage after B arrives. Its host table looks right but its logits change. Compare the IDs used by the multi-page attention read to the IDs used for writes. |

If you run the full repository suite on P3, the existing
`test_failure_rollback_and_exhaustion` also catches this fault. Its retry
after a failed forward pass is a second way to reproduce the same problem.

[Next → Share a physical page without letting one request corrupt another](03-prefix.md)
