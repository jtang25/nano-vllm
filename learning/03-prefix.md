[Guide](README.md) · [← Paged KV](02-pages.md) · 3 of 5 · [Next → Continuous batching](04-batching.md)

# Can two requests share a prompt safely?

For a fixed causal model and the same starting positions, the K/V of a common
prefix depend only on tokens in that prefix. We can skip repeated work by
giving a second cache references to the same pages. That saves memory until
a writer tries to change a page someone else can still read.

## Predict the first private write

Use width 2. A has already processed `[1, 2, 3, 4]`. Save a snapshot for
`[1, 2, 3]`. B asks for `[1, 2, 3, 9]`. After lookup, A, the snapshot and B
all reference both pages. The snapshot and B have a logical length of 3.
The physical fourth slot already contains K/V for token 4.

| Moment | A | Snapshot | B | References to pages 0, 1, 2 |
| --- | --- | --- | --- | --- |
| After lookup | [0, 1] | [0, 1] | [0, 1] | 3, 3, 0 |
| After B processes 9 | [0, 1] | [0, 1] | [0, 2] | 3, 2, 1 |

**Copy-on-write** gives B a private copy of page 1 just before overwriting its
second slot. Page 0 stays shared. Copying must preserve the K/V for token 3.

## Annotated code tour

1. [Engine.step](../runtime/engine.py#L130-L140) stores `tokens[:-1]` when the
   prompt first finishes. [PrefixStore.put](../storage/prefix_cache.py#L12-L19)
   forks the cache to that shorter length. Evicting the least recently used
   entry closes the snapshot.
2. [PrefixStore.get](../storage/prefix_cache.py#L21-L30) takes the longest
   **strict** matching prefix and returns another fork. A snapshot holds K/V
   only. Processing at least the last prompt token recovers the logits for
   the first generated token. A hit updates recency.
3. [PagedCache.fork](../storage/paged_cache.py#L101-L112) slices the page
   table and sets every child layer's logical length.
   [BlockPool.retain and release](../storage/paged_cache.py#L32-L45) track
   distinct owners. Closing A leaves shared pages valid for the snapshot.
4. [PagedCache.reserve](../storage/paged_cache.py#L79-L99) checks overlap
   between the write interval `[start, end)` and each shared block. It
   allocates copies and growth pages in one operation, copies K and V for
   all layers, then changes ownership and the table. If allocation fails,
   the old mapping remains usable.
5. [Admission](../runtime/engine.py#L95-L111) includes the store's
   [distinct pinned blocks](../storage/prefix_cache.py#L32-L39) when deciding
   whether to clear snapshots. Cached work can outlive the request that paid
   for it. Enable storage with `prefix_entries` greater than zero.

## Rebuild and run

[prefix.py](prefix.py) extends lesson 2. Implement a fork by copying the ID
list and incrementing counts. In an append-only table with no spare pages,
only a partially filled last page can overlap a new write. Reserve a private
copy and all growth pages together. Keep a bounded ordered dictionary of
snapshots. This version uses counts where the engine keeps owner identities.

```sh
python -m learning.prefix
python -m unittest discover -s tests -p test_learning.py -k test_prefix -v
```

Compare the printed counts with the table. The last forward pass for each
branch appends the same token 5 and checks against its own complete history.
**Try it** with width 3. The saved prefix now ends on a boundary. Predict how
many pages the child retains and which new pages it needs for 9 and 5.

## Check your understanding

1. Why would a cache keyed only by the last two token IDs of a prompt be unsafe?
2. Why can a three-token fork retain a physical page containing four tokens without seeing token 4?
3. How many additional pages does an append of three tokens to a shared length-3 cache require at width 4?
4. What happens to the written page if the parent and snapshot both close before the child appends?
5. Why can summing every request's assigned bytes overestimate physical use and also miss memory held after requests finish?

[Compare answers](answers.md#prefix-sharing)

## Find the bug

Use the [exercise workflow](README.md#find-the-bug) and [prefix cases](../tests/test_serving.py#L95-L131).

| ID | Branch | Symptom and investigation |
| --- | --- | --- |
| C1 | [`exercise/c1`](https://github.com/jtang25/nano-vllm/tree/exercise/c1) | A shorter follow-up prompt finds a hit but has no input left to compute logits. Compare all matching keys. |
| C2 | [`exercise/c2`](https://github.com/jtang25/nano-vllm/tree/exercise/c2) | Two branches use an extra block despite diverging exactly on a page boundary. Draw the write interval. |
| C3 | [`exercise/c3`](https://github.com/jtang25/nano-vllm/tree/exercise/c3) | A third reader changes an earlier reader's logits. Trace every owner of the partially visible page before the writer appends. |

[Next → Run requests of different ages together](04-batching.md)
