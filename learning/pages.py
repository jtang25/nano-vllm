"""Lesson 2. A fixed pool, a logical page table and real decoder K/V writes."""
from math import ceil

import torch

from learning.tiny import tiny


class Pool:
    def __init__(self, model, blocks=6, width=2):
        if min(blocks, width) < 1:
            raise ValueError("invalid pool shape")
        self.width = width
        self.free = list(reversed(range(blocks)))
        self.refs = [0] * blocks
        # One physical ID addresses both K and V in every layer.
        self.data = torch.empty(blocks, model.n_layers, 2, model.n_kv_heads, width,
                                model.d_head, dtype=model.dtype)

    def take(self, count):
        if count > len(self.free):
            raise MemoryError("no room for this append")
        ids = [self.free.pop() for _ in range(count)]
        for page in ids:
            self.refs[page] = 1
        return ids

    def drop(self, ids):
        for page in ids:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                self.free.append(page)


class Table:
    def __init__(self, pool):
        self.pool, self.ids, self.length = pool, [], 0

    def reserve(self, end):
        needed = ceil(end / self.pool.width)
        self.ids.extend(self.pool.take(needed - len(self.ids)))

    def truncate(self, length):
        if not 0 <= length <= self.length:
            raise ValueError("invalid rollback")
        keep = ceil(length / self.pool.width)
        self.pool.drop(self.ids[keep:])
        del self.ids[keep:]
        self.length = length

    @torch.inference_mode()
    def run(self, model, tokens):
        if not tokens or self.length + len(tokens) > model.config.max_seq_len:
            raise ValueError("invalid chunk")
        end = self.length + len(tokens)
        self.reserve(end)
        positions = torch.arange(self.length, end)
        x = model.token_embedding(torch.tensor([tokens]))
        for i, block in enumerate(model.layers):
            x = block(x, positions, Layer(self, i))
        self.length = end
        return model.lm_head(model.final_norm(x))


class Layer:
    """Expose append() to the model's ordinary dense attention."""
    def __init__(self, table, index):
        self.table, self.index, self.length = table, index, table.length

    def append(self, k, v):
        pool, ids = self.table.pool, self.table.ids
        for offset in range(k.shape[2]):
            logical, slot = divmod(self.length + offset, pool.width)
            page = pool.data[ids[logical], self.index]
            page[0, :, slot] = k[0, :, offset]
            page[1, :, slot] = v[0, :, offset]
        # Materialize in logical order for clarity. Ignore unused tail slots.
        end = self.length + k.shape[2]
        pages = pool.data[ids, self.index]  # [pages, 2, heads, width, dim]
        dense = pages.permute(1, 2, 0, 3, 4).flatten(2, 3)
        return dense[0:1, :, :end], dense[1:2, :, :end]


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = tiny()
    pool = Pool(model)
    a, b = Table(pool), Table(pool)
    a.run(model, [1, 2])
    b.run(model, [8])
    actual = a.run(model, [3, 4, 5])
    print("A", a.ids, "B", b.ids, "free", pool.free)
    torch.testing.assert_close(actual, model(torch.tensor([[1, 2, 3, 4, 5]]))[:, 2:])
    a.truncate(2)
    print("after rollback", a.ids, "free", pool.free)
    a.truncate(0)
    b.truncate(0)
    assert not any(pool.refs)
