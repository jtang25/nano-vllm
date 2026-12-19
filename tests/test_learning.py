"""Check the small implementations against uncached execution."""
import unittest

import torch

from learning.batching import Continuous
from learning.pages import Pool, Table
from learning.prefix import Prefixes, Shared
from learning.scheduler import Scheduler
from learning.tiny import greedy, tiny
from learning.verification import Verifier


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = tiny()

    def test_scheduler(self):
        server = Scheduler(self.model, blocks=4, budget=2)
        a = server.submit("A", [1, 2, 3], 2)
        b = server.submit("B", [4], 1)
        c = server.submit("C", [5], 2)
        self.assertEqual(server.step(), [("A", 2, None)])
        self.assertEqual((server.used, c.state), (4, "waiting"))
        self.assertEqual([row[0] for row in server.step()], ["B", "A"])
        self.assertEqual(b.state, "finished")
        self.assertEqual(b.generated, greedy(self.model, [4], 1))
        server.cancel(a)
        server.cancel(a)
        self.assertEqual(server.used, 0)
        server.step()
        server.step()
        self.assertEqual(c.generated, greedy(self.model, [5], 2))
        self.assertEqual(server.step(), [])

    @torch.inference_mode()
    def test_pages(self):
        pool = Pool(self.model, blocks=4)
        a, b = Table(pool), Table(pool)
        a.run(self.model, [1])
        b.run(self.model, [3])
        actual = a.run(self.model, [2, 3, 4, 5])
        self.assertEqual(a.ids, [0, 2, 3])
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 3, 4, 5]]))[:, 1:])
        a.truncate(3)
        with self.assertRaises(MemoryError):
            a.run(self.model, [7, 8, 9, 10])
        self.assertEqual((a.ids, pool.free), ([0, 2], [3]))
        actual = a.run(self.model, [9, 8])
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 3, 9, 8]]))[:, 3:])
        a.truncate(0)
        b.truncate(0)
        self.assertEqual(sorted(pool.free), list(range(4)))

    @torch.inference_mode()
    def test_prefix(self):
        pool, store = Pool(self.model, blocks=3), Prefixes(capacity=1)
        parent = Shared(pool)
        parent.run(self.model, [1, 2, 3, 4])
        store.save([1, 2, 3, 4], parent)
        self.assertIsNone(store.lookup([1, 2, 3]))
        child = store.lookup([1, 2, 3, 9])
        self.assertEqual(pool.refs, [3, 3, 0])
        with self.assertRaises(MemoryError):
            child.run(self.model, [9, 5])
        self.assertEqual(pool.refs, [3, 3, 0])
        child.run(self.model, [9])
        self.assertEqual(pool.refs, [3, 2, 1])
        store.save([1, 2, 3], child)
        self.assertEqual(pool.refs, [3, 1, 1])
        store.clear()
        child.truncate(0)
        actual = parent.run(self.model, [5])
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 3, 4, 5]]))[:, -1:])
        parent.truncate(0)
        self.assertEqual(sorted(pool.free), [0, 1, 2])

    def test_batching(self):
        server = Continuous(self.model, blocks=8, budget=4)
        a = server.submit("A", [1, 2], 4)
        b = server.submit("B", [3], 1)
        server.step()
        c = server.submit("C", [4, 5, 6, 7], 2)
        mixed = server.step()
        self.assertEqual([(name, n) for name, n, _ in mixed], [("A", 1), ("C", 3)])
        self.assertIsNone(mixed[-1][-1])
        server.step()
        server.step()
        for job, prompt in ((a, [1, 2]), (b, [3]), (c, [4, 5, 6, 7])):
            self.assertEqual(job.generated, greedy(self.model, prompt, job.limit))
        self.assertEqual(server.used, 0)

    def test_verification(self):
        prompt = [1, 2, 3]
        expected = greedy(self.model, prompt, 7)
        for reject in range(4):
            verifier = Verifier(self.model, prompt, 7)
            guesses = expected[:4]
            guesses[reject] = (guesses[reject] + 1) % self.model.vocab_size
            self.assertEqual(verifier.step(guesses), (reject, expected[:reject + 1]))
            self.assertEqual(verifier.pending, expected[reject])
            self.assertEqual([c.length for c in verifier.cache], [len(prompt) + reject] * 2)
            verifier.step([])
            verifier.step(expected[reject + 2:] + [0])
            self.assertEqual(verifier.tokens, prompt + expected)
            self.assertEqual(verifier.remaining, 0)
        verifier = Verifier(self.model, prompt, 4, eos=expected[0])
        self.assertEqual(verifier.step(expected), (1, expected[:1]))
        self.assertEqual(verifier.cache[0].length, 4)

    def test_sampled_verification(self):
        verifier = Verifier(self.model, [4, 5], 3, sample=True)
        p = verifier.first.softmax(-1)
        self.assertEqual(verifier.step([3], [p])[0], 1)
        self.assertEqual(len(verifier.tokens), 4)
        verifier.step([])
        self.assertEqual(verifier.remaining, 0)
