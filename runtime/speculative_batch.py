"""Shared batched verifier for learned-draft and lookup proposals."""
from dataclasses import dataclass, field
import time

import torch

from model.device import token_chunks
from storage.paged_cache import PagedCache
from runtime.proposers import Commit, DraftModelProposer
from runtime.sampling import SamplingParams, draw, residual_distribution


@dataclass
class BatchSpecResult:
    tokens: list[list[int]]
    generated: list[list[int]]
    token_times: list[list[float]]
    prefill_done_at: float | None = None
    target_calls: int = 0
    draft_calls: int = 0
    proposer_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    bonus_tokens: int = 0
    rounds: list[dict] = field(default_factory=list)


def _accept_or_correct(logits, token, proposal_distribution, params, rng):
    """Sampled acceptance test; greedy verification compares argmaxes in the caller."""
    target_distribution = params.probabilities(logits)
    if proposal_distribution is None:
        probability = target_distribution[token]
    else:
        probability = torch.minimum(torch.ones_like(target_distribution[token]),
                                    target_distribution[token] / proposal_distribution[token])
    if bool(torch.rand((), device=logits.device, generator=rng) < probability):
        return True, None
    if proposal_distribution is None:
        # Point-mass proposal: the residual is the target with the rejected token removed.
        residual = target_distribution.clone()
        residual[token] = 0
        residual /= residual.sum()
    else:
        residual = residual_distribution(target_distribution, proposal_distribution)
    return False, draw(residual, rng)


def _sample(logits_rows, params, rngs):
    if params.temperature == 0:
        return torch.stack(logits_rows).argmax(-1).tolist()
    return [draw(params.probabilities(logits), rng) for logits, rng in zip(logits_rows, rngs)]


def _validate_prompts(prompts, vocab_size):
    # Checked on the host so the model can skip a device-side range check on every forward.
    for prompt in prompts:
        if not prompt or any(type(t) is not int or not 0 <= t < vocab_size for t in prompt):
            raise ValueError("prompts must contain valid integer token IDs")


@torch.inference_mode()
def speculative_batch_with_proposer(target, proposer, prompts, max_new_tokens=32, lookahead=4,
                                    params=None, seed=0, target_pool=None, eos_token_id=None):
    if not prompts or type(max_new_tokens) is not int or max_new_tokens < 1 or type(lookahead) is not int or lookahead < 1:
        raise ValueError("nonempty prompts and positive budgets required")
    if target.training:
        raise ValueError("target must be in eval mode")
    _validate_prompts(prompts, target.vocab_size)
    params = params or SamplingParams()
    result = BatchSpecResult([list(p) for p in prompts], [[] for _ in prompts], [[] for _ in prompts])
    caches = []
    for prompt in prompts:
        capacity = len(prompt) + max_new_tokens
        if capacity > target.config.max_seq_len:
            raise ValueError("generation budget exceeds target context")
        caches.append(PagedCache(target_pool) if target_pool is not None else target.make_kv_caches(1, capacity))
    rngs = [torch.Generator(device=target.device).manual_seed(seed + i) for i in range(len(prompts))]
    # pending[i] is the last emitted token, not yet in the target cache. It leads the next
    # verification row, so row position j scores proposal j and the final position gives the bonus.
    pending = {}
    active = list(range(len(prompts)))

    def target_call(indices, rows, last_only=False):
        chunks = token_chunks(rows, target.device)
        selected_caches = [caches[i] for i in indices]
        if hasattr(target, "forward_batch"):
            outputs = target.forward_batch(chunks, selected_caches, last_only=last_only)
        else:
            outputs = [target(chunk, caches=cache) for chunk, cache in zip(chunks, selected_caches)]
            if last_only:
                outputs = [output[:, -1:] for output in outputs]
        result.target_calls += 1
        return {i: output[0] for i, output in zip(indices, outputs)}

    def emit(index, token):
        result.tokens[index].append(token)
        result.generated[index].append(token)
        result.token_times[index].append(time.perf_counter())
        return token == eos_token_id or len(result.generated[index]) == max_new_tokens

    try:
        # prefill and cache; the first token comes straight from the prefill logits, so time to
        # first token does not wait for draft prefill, proposals or a verification pass
        prefill = target_call(active, prompts, last_only=True)
        first = _sample([prefill[i][-1] for i in active], params, [rngs[i] for i in active])
        continuing = []
        for index, token in zip(active, first):
            if not emit(index, token):
                pending[index] = token
                continuing.append(index)
        active = continuing
        if active:
            # fill draft cache
            proposer.prepare([list(t) for t in result.tokens], max_new_tokens - 1, params, rngs)
        if target.device.type == "cuda":
            torch.cuda.synchronize(target.device)
        result.prefill_done_at = time.perf_counter()
        while active:
            # base stores each req's committed seq len
            base = {i: len(result.tokens[i]) for i in active}
            # The verifier always emits one token itself (correction or bonus), so propose at
            # most remaining - 1.
            budgets = {i: min(lookahead, max_new_tokens - len(result.generated[i]) - 1) for i in active}
            proposals = proposer.propose(active, result.tokens, budgets, eos_token_id)
            rows = [[pending[i]] + proposals[i].tokens for i in active]
            verification = target_call(active, rows)
            greedy = None
            if params.temperature == 0:
                # One argmax and one host read for the whole round.
                flat = torch.cat([verification[i] for i in active]).argmax(-1).tolist()
                greedy, start = {}, 0
                for index, row in zip(active, rows):
                    greedy[index] = flat[start:start + len(row)]
                    start += len(row)

            continuing, commits, accepted_round = [], [], {}
            for index in active:
                proposal = proposals[index]
                verified = verification[index]
                result.proposed += len(proposal.tokens)
                accepted = 0
                replacement = None
                stopped = False
                # accept prefix
                for offset, token in enumerate(proposal.tokens):
                    if greedy is not None:
                        accepted_token = token == greedy[index][offset]
                        correction = greedy[index][offset]
                    else:
                        accepted_token, correction = _accept_or_correct(
                            verified[offset], token, proposal.distributions[offset], params, rngs[index])
                    if not accepted_token:
                        replacement = correction
                        break
                    accepted += 1
                    if emit(index, token):
                        stopped = True
                        break
                result.accepted += accepted
                accepted_round[str(index)] = accepted
                # rollback caches: keep the pending token plus the accepted proposals
                target.rollback(caches[index], base[index] + accepted)
                if not stopped and replacement is None:
                    # bonus token
                    last = len(proposal.tokens)
                    replacement = (greedy[index][last] if greedy is not None
                                   else draw(params.probabilities(verified[last]), rngs[index]))
                    if proposal.tokens:
                        result.bonus_tokens += 1
                if not stopped:
                    stopped = emit(index, replacement)
                commits.append(Commit(index, base[index], accepted, None if stopped else replacement, stopped))
                if not stopped:
                    pending[index] = replacement
                    continuing.append(index)
            # tell proposer
            proposer.commit(commits)
            result.rounds.append(accepted_round)
            active = continuing
        result.proposer_calls = proposer.calls
        result.draft_calls = proposer.calls if isinstance(proposer, DraftModelProposer) else 0
        return result
    finally:
        proposer.close()
        for cache in caches:
            if isinstance(cache, PagedCache):
                cache.close()


def speculative_batch(target, draft, prompts, max_new_tokens=32, lookahead=4, params=None, seed=0,
                      target_pool=None, draft_pool=None, eos_token_id=None):
    proposer = DraftModelProposer(target, draft, draft_pool)
    return speculative_batch_with_proposer(target, proposer, prompts, max_new_tokens, lookahead,
                                           params, seed, target_pool, eos_token_id)
