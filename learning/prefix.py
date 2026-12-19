"""Lesson 3. Keep read-only snapshots and isolate a writer on divergence."""
from collections import OrderedDict
from math import ceil

import torch

from learning.pages import Pool, Table
from learning.tiny import tiny


class Shared(Table):
    def fork(self, length):
        if not 0 <= length <= self.length:
            raise ValueError("invalid prefix")
        child = Shared(self.pool)
        child.length = length
        child.ids = self.ids[:ceil(length / self.pool.width)]
        for page in child.ids:
            self.pool.refs[page] += 1
        return child

    def reserve(self, end):
        width = self.pool.width
        extra = ceil(end / width) - len(self.ids)
        # Append-only writes can intersect at most one existing page.
        copy_tail = self.length % width != 0 and self.pool.refs[self.ids[-1]] > 1
        fresh = self.pool.take(extra + int(copy_tail))
        if copy_tail:
            old, new = self.ids[-1], fresh.pop()
            self.pool.data[new].copy_(self.pool.data[old])
            self.ids[-1] = new
            self.pool.drop([old])
        self.ids.extend(fresh)


class Prefixes:
    def __init__(self, capacity=2):
        self.capacity = capacity
        self.entries = OrderedDict()

    def save(self, prompt, table):
        key = tuple(prompt[:-1])
        if not key or key in self.entries or self.capacity < 1:
            return
        self.entries[key] = table.fork(len(key))
        if len(self.entries) > self.capacity:
            _, oldest = self.entries.popitem(last=False)
            oldest.truncate(0)

    def lookup(self, prompt):
        for length in range(len(prompt) - 1, 0, -1):
            key = tuple(prompt[:length])
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key].fork(length)
        return None

    def clear(self):
        for snapshot in self.entries.values():
            snapshot.truncate(0)
        self.entries.clear()


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = tiny()
    pool, store = Pool(model, width=2), Prefixes()
    parent = Shared(pool)
    parent.run(model, [1, 2, 3, 4])
    store.save([1, 2, 3, 4], parent)
    child = store.lookup([1, 2, 3, 9])
    print("before", parent.ids, child.ids, pool.refs)
    child.run(model, [9])
    print("after ", parent.ids, child.ids, pool.refs)
    for table, tail in ((parent, 4), (child, 9)):
        actual = table.run(model, [5])
        expected = model(torch.tensor([[1, 2, 3, tail, 5]]))[:, -1:]
        torch.testing.assert_close(actual, expected)
        table.truncate(0)
    store.clear()
    assert not any(pool.refs)
