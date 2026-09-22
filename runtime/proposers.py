"""Proposal interface and learned-draft implementation."""
from dataclasses import dataclass
from typing import Protocol

import torch

from model.device import token_chunks
from storage.paged_cache import PagedCache
from runtime.sampling import draw
from model.tokenizer import check_tokenizers


@dataclass
class Proposal:
    tokens: list[int]
    distributions: list[torch.Tensor | None]

    def __post_init__(self):
        if len(self.tokens) != len(self.distributions):
            raise ValueError("each proposed token needs a proposal distribution")


@dataclass(frozen=True)
class Commit:
    sequence: int
    base_length: int
    accepted: int
    emitted: int | None
    stopped: bool


class Proposer(Protocol):
    calls: int

    # histories: each sequence's tokens when speculation starts (prompt plus the first
    # target-sampled token); max_new_tokens: tokens still to generate after that.
    def prepare(self, histories, max_new_tokens, params, rngs): ...
    def propose(self, indices, histories, budgets, eos_token_id=None): ...
    def commit(self, commits): ...
    def close(self): ...


class DraftModelProposer:
    """Autoregressive proposals from a smaller decoder model."""

    def __init__(self, target, draft, pool=None):
        if target.device != draft.device or target.vocab_size != draft.vocab_size:
            raise ValueError("target and draft must share device and token vocabulary")
        check_tokenizers(target, draft)
        if target.training or draft.training:
            raise ValueError("target and draft must be in eval mode")
        self.draft = draft
        self.pool = pool
        self.caches = []
        self.next_logits = {}
        self.params = None
        self.rngs = None
        self.calls = 0
        # Last proposal per sequence, sampled but not yet run through the draft: its logits are
        # never needed, so commit() feeds it together with the emitted token when accepted.
        self.unfed = {}

    def _call(self, indices, rows):
        chunks = token_chunks(rows, self.draft.device)
        caches = [self.caches[i] for i in indices]
        if hasattr(self.draft, "forward_batch"):
            outputs = self.draft.forward_batch(chunks, caches, last_only=True)
        else:
            outputs = [self.draft(chunk, caches=cache)[:, -1:] for chunk, cache in zip(chunks, caches)]
        self.calls += 1
        return {i: output[0] for i, output in zip(indices, outputs)}

    def prepare(self, histories, max_new_tokens, params, rngs):
        self.params = params
        self.rngs = rngs
        self.calls = 0
        self.caches = []
        self.unfed = {}
        for history in histories:
            capacity = len(history) + max_new_tokens
            if capacity > self.draft.config.max_seq_len:
                raise ValueError("generation budget exceeds draft context")
            cache = PagedCache(self.pool) if self.pool is not None else self.draft.make_kv_caches(1, capacity)
            self.caches.append(cache)
        indices = list(range(len(histories)))
        outputs = self._call(indices, histories)
        self.next_logits = {i: outputs[i][-1] for i in indices}

    def propose(self, indices, histories, budgets, eos_token_id=None):
        proposals = {i: Proposal([], []) for i in indices}
        self.unfed = {}
        for step in range(max(budgets.values(), default=0)):
            eligible = [i for i in indices if step < budgets[i] and
                        (not proposals[i].tokens or proposals[i].tokens[-1] != eos_token_id)]
            if not eligible:
                break
            if self.params.temperature == 0:
                # One argmax and one host read for the whole batch, not one per sequence.
                distributions = [None] * len(eligible)
                tokens = torch.stack([self.next_logits[i] for i in eligible]).argmax(-1).tolist()
            else:
                distributions = [self.params.probabilities(self.next_logits[i]) for i in eligible]
                tokens = [draw(d, self.rngs[i]) for d, i in zip(distributions, eligible)]
            feed = []
            for index, token, distribution in zip(eligible, tokens, distributions):
                proposals[index].tokens.append(token)
                proposals[index].distributions.append(distribution)
                if step + 1 < budgets[index] and token != eos_token_id:
                    feed.append(index)
                else:
                    self.unfed[index] = (step, token)
            if feed:
                outputs = self._call(feed, [[proposals[i].tokens[-1]] for i in feed])
                for index in feed:
                    self.next_logits[index] = outputs[index][-1]
        return proposals

    def commit(self, commits):
        continuing, rows = [], []
        for commit in commits:
            step, token = self.unfed.pop(commit.sequence, (None, None))
            if step is not None and commit.accepted > step:
                # Every proposal was accepted; the draft cache is only missing the unfed last one.
                prefix = [token]
            else:
                self.draft.rollback(self.caches[commit.sequence], commit.base_length + commit.accepted)
                prefix = []
            if not commit.stopped and commit.emitted is not None:
                continuing.append(commit.sequence)
                rows.append(prefix + [commit.emitted])
        if continuing:
            outputs = self._call(continuing, rows)
            for index in continuing:
                self.next_logits[index] = outputs[index][-1]

    def close(self):
        for cache in self.caches:
            if isinstance(cache, PagedCache):
                cache.close()
        self.caches = []
