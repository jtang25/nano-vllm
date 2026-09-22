import unittest
import torch

from runtime.generation import generate
from runtime.sampling import SamplingParams
from runtime.prompt_lookup import NgramProposer
from runtime.speculative_batch import speculative_batch, speculative_batch_with_proposer
from test_inference import tiny, pool_for


class BatchSpecTests(unittest.TestCase):
    @torch.inference_mode()
    def test_ragged_batch_matches_target(self):
        torch.manual_seed(4)
        target, draft = tiny(), tiny(n_layers=1)
        prompts = [[1, 2], [3, 4, 2, 1], [1]]
        expected = [generate(target, p, 9, SamplingParams(0)).tokens for p in prompts]
        for paged in (False, True):
            tp, dp = (pool_for(target, 32), pool_for(draft, 32)) if paged else (None, None)
            result = speculative_batch(target, draft, prompts, 9, 4, SamplingParams(0), target_pool=tp, draft_pool=dp)
            self.assertEqual(result.tokens, expected)
            self.assertEqual(result.target_calls, len(result.rounds) + 1)
            if paged:
                self.assertEqual(len(tp.free), tp.n_blocks)
                self.assertEqual(len(dp.free), dp.n_blocks)

    @torch.inference_mode()
    def test_full_acceptance_uses_lookahead_draft_calls_per_round(self):
        # The last proposal is fed with the emitted token in commit(), not in its own draft step.
        torch.manual_seed(5)
        model = tiny()
        prompt, lookahead, tokens = [1, 2, 3], 3, 13
        expected = generate(model, prompt, tokens, SamplingParams(0)).tokens
        for paged in (False, True):
            tp, dp = (pool_for(model, 32), pool_for(model, 32)) if paged else (None, None)
            result = speculative_batch(model, model, [prompt], tokens, lookahead, SamplingParams(0),
                                       target_pool=tp, draft_pool=dp)
            self.assertEqual(result.tokens, [expected])
            self.assertEqual(result.accepted, result.proposed)
            # 1 prefill token, then 3 rounds of 3 accepted + 1 bonus.
            self.assertEqual([r["0"] for r in result.rounds], [3, 3, 3])
            # Draft prefill, then lookahead calls per round; the final round has nothing to commit.
            self.assertEqual(result.draft_calls, 1 + 3 * lookahead - 1)

    @torch.inference_mode()
    def test_first_token_precedes_proposer_prefill(self):
        model = tiny()
        seen = []

        class RecordingProposer(NgramProposer):
            def prepare(self, histories, max_new_tokens, params, rngs):
                seen.append(([list(h) for h in histories], max_new_tokens))
                super().prepare(histories, max_new_tokens, params, rngs)

        prompts = [[1, 2], [3, 4, 2]]
        result = speculative_batch_with_proposer(model, RecordingProposer(), prompts, 6, 4, SamplingParams(0))
        histories, remaining = seen[0]
        self.assertEqual(histories, [p + [g[0]] for p, g in zip(prompts, result.generated)])
        self.assertEqual(remaining, 5)
        self.assertTrue(all(times[0] <= result.prefill_done_at for times in result.token_times))

    def test_rejects_out_of_vocabulary_prompt_on_host(self):
        model = tiny()
        with self.assertRaises(ValueError):
            speculative_batch(model, model, [[1, model.vocab_size]], 4)
