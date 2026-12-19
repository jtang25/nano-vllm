"""One CPU regression per exercise. Each passes on the learning branch."""
import unittest
from unittest.mock import patch

import torch

from learning.tiny import greedy, tiny
from runtime.engine import Engine
from runtime.generation import generate
from runtime.prompt_lookup import NgramProposer
from runtime.sampling import SamplingParams
from runtime.speculative_batch import _accept_or_correct, speculative_batch, speculative_batch_with_proposer
from storage.paged_cache import BlockPool, PagedCache
from storage.prefix_cache import PrefixStore


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = tiny()

    def pool(self, blocks=8, width=4):
        m = self.model
        return BlockPool(m.n_layers, blocks, width, m.n_kv_heads, m.d_head, device=m.device, dtype=m.dtype)

    def test_s1_two_short_jobs_fit(self):
        engine = Engine(self.model, self.pool(blocks=2))
        self.addCleanup(engine.close)
        a = engine.submit([1], 2)
        b = engine.submit([2], 2)
        self.assertEqual([key for key, _ in engine.step()], [a, b])
        self.assertEqual(engine.credits, 2)

    def test_s2_cancel_in_queue(self):
        engine = Engine(self.model, self.pool(), max_requests=1)
        self.addCleanup(engine.close)
        a = engine.submit([1, 2, 3, 4], 2)
        b = engine.submit([5], 2)
        engine.step()
        self.assertEqual(engine.requests[b].status, "waiting")
        engine.cancel(b)
        self.assertEqual(engine.credits, engine.requests[a].credit)
        engine.step()
        self.assertEqual(engine.credits, 0)

    def test_s3_decode_latency(self):
        engine = Engine(self.model, self.pool(), max_batch_tokens=1, decode_first=True)
        self.addCleanup(engine.close)
        a = engine.submit([1], 2)
        engine.submit([2, 3], 1)
        self.assertEqual([key for key, _ in engine.step()], [a])
        self.assertEqual([key for key, _ in engine.step()], [a])

    @torch.inference_mode()
    def test_p1_rollback_at_boundary(self):
        pool = self.pool(blocks=2, width=2)
        cache = PagedCache(pool)
        self.addCleanup(cache.close)
        self.model(torch.tensor([[1, 2, 3]]), caches=cache)
        cache.truncate(2)
        self.assertEqual(len(pool.free), 1)
        self.assertEqual(len(cache.block_table), 1)
        logits = self.model(torch.tensor([[9]]), caches=cache)
        torch.testing.assert_close(logits, self.model(torch.tensor([[1, 2, 9]]))[:, -1:])

    @torch.inference_mode()
    def test_p2_out_of_space(self):
        pool = self.pool(blocks=2, width=2)
        cache = PagedCache(pool)
        self.addCleanup(cache.close)
        self.model(torch.tensor([[1, 2]]), caches=cache)
        with self.assertRaises(MemoryError):
            self.model(torch.tensor([[3, 4, 5]]), caches=cache)
        self.assertEqual(len(pool.free), 1)
        self.assertEqual(set(pool.owners), set(cache.block_table))
        self.model(torch.tensor([[9]]), caches=cache)

    @torch.inference_mode()
    def test_p3_same_size_new_mapping(self):
        pool = self.pool(width=2)
        pool.attention_tile_tokens = 4
        a, b = PagedCache(pool), PagedCache(pool)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        self.model(torch.tensor([[1, 2, 3, 4]]), caches=a)
        a.truncate(1)
        self.model(torch.tensor([[7, 8]]), caches=b)
        actual = self.model(torch.tensor([[2, 5, 6]]), caches=a)
        self.assertEqual(a.block_table, [0, 2])
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 5, 6]]))[:, 1:])

    @torch.inference_mode()
    def test_c1_shorter_prompt(self):
        parent, store = PagedCache(self.pool()), PrefixStore()
        self.addCleanup(parent.close)
        self.addCleanup(store.clear)
        self.model(torch.tensor([[1, 2, 3, 4]]), caches=parent)
        store.put([1, 2], parent)
        store.put([1, 2, 3], parent)
        hit = store.get([1, 2, 3])
        self.addCleanup(hit.close)
        self.assertEqual(hit.length, 2)
        actual = self.model(torch.tensor([[3]]), caches=hit)
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 3]]))[:, -1:])

    @torch.inference_mode()
    def test_c2_aligned_fork(self):
        parent = PagedCache(self.pool(width=2))
        self.addCleanup(parent.close)
        self.model(torch.tensor([[1, 2]]), caches=parent)
        child = parent.fork()
        self.addCleanup(child.close)
        self.model(torch.tensor([[3]]), caches=child)
        self.assertEqual(child.block_table[:1], parent.block_table)
        self.assertEqual(len(parent.pool.owners), 2)

    @torch.inference_mode()
    def test_c3_three_readers(self):
        parent = PagedCache(self.pool())
        self.addCleanup(parent.close)
        self.model(torch.tensor([[1, 2, 3]]), caches=parent)
        snapshot, writer = parent.fork(), parent.fork(2)
        self.addCleanup(snapshot.close)
        self.addCleanup(writer.close)
        self.model(torch.tensor([[9]]), caches=writer)
        actual = self.model(torch.tensor([[4]]), caches=snapshot)
        torch.testing.assert_close(actual, self.model(torch.tensor([[1, 2, 3, 4]]))[:, -1:])

    def test_b1_backfill(self):
        engine = Engine(self.model, self.pool(), max_batch_tokens=3, chunked_prefill=False)
        self.addCleanup(engine.close)
        a = engine.submit([1], 3)
        engine.step()
        b = engine.submit([2, 3, 4], 1)
        c = engine.submit([5], 1)
        self.assertEqual([key for key, _ in engine.step()], [a, c])
        self.assertEqual(engine.requests[b].cache.length, 0)

    def test_b2_seeded_neighbor(self):
        engine = Engine(self.model, self.pool())
        self.addCleanup(engine.close)
        engine.submit([1], 3, seed=42)
        engine.step()
        late = engine.submit([2, 3], 4, seed=17)
        expected = generate(self.model, [2, 3], 4, seed=17).generated
        self.assertEqual(engine.run()[late].generated, expected)

    @torch.inference_mode()
    def test_b3_invalid_row(self):
        pool = self.pool(width=2)
        a, b = PagedCache(pool), PagedCache(pool)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        self.model(torch.tensor([[1]]), caches=a)
        before = list(pool.free)
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            self.model.forward_batch([torch.tensor([[2, 3]]), torch.tensor([[-1]])], [a, b])
        self.assertEqual((a.length, b.length), (1, 0))
        self.assertEqual(pool.free, before)

    def test_v1_accepted_stop(self):
        prompt = [1, 2, 3]
        eos = greedy(self.model, prompt, 1)[0]
        result = speculative_batch(self.model, self.model, [prompt], 5, 3, SamplingParams(0), eos_token_id=eos)
        self.assertEqual(result.generated, [[eos]])
        self.assertEqual(result.accepted, 1)
        self.assertEqual(result.bonus_tokens, 0)

    @torch.inference_mode()
    def test_v2_empty_lookup(self):
        # Relabel the top logit as ID 0 to exercise a valid zero-valued token.
        prompt = [1, 2, 3]
        best = greedy(self.model, prompt, 1)[0]
        weights = self.model.lm_head.weight
        weights[[0, best]] = weights[[best, 0]]
        expected = greedy(self.model, prompt, 2)
        self.assertEqual(expected[0], 0)
        self.assertNotEqual(expected[1], 0)
        result = speculative_batch_with_proposer(self.model, NgramProposer(), [prompt], 2, 2, SamplingParams(0))
        self.assertEqual(result.generated, [expected])
        self.assertEqual(result.proposed, 0)

    @torch.inference_mode()
    def test_v3_rejected_lookup(self):
        logits = self.model(torch.tensor([[1, 2, 1]]))[0, -1]
        params = SamplingParams()
        # Force rejection, then inspect the law passed to the categorical sampler.
        with patch("runtime.speculative_batch.torch.rand", return_value=torch.tensor(0.99999)), \
             patch("runtime.speculative_batch.draw", return_value=3) as draw:
            accepted, _ = _accept_or_correct(logits, 2, None, params, torch.Generator())
        self.assertFalse(accepted)
        expected = params.probabilities(logits)
        expected[2] = 0
        torch.testing.assert_close(draw.call_args.args[0], expected / expected.sum())
