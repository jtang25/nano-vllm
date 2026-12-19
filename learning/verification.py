"""Lesson 5. Verify one row of proposals with one causal target pass per round."""
import torch

from learning.tiny import greedy, tiny


class Verifier:
    def __init__(self, model, prompt, limit, *, eos=None, sample=False, seed=0):
        if not prompt or limit < 1:
            raise ValueError("need a prompt and a positive budget")
        self.model, self.eos = model, eos
        self.sample, self.rng = sample, torch.Generator().manual_seed(seed)
        self.cache = model.make_kv_caches(1, len(prompt) + limit)
        self.tokens, self.remaining = list(prompt), limit
        self.pending = None
        with torch.inference_mode():
            self.first = model(torch.tensor([prompt]), caches=self.cache)[0, -1]

    def draw(self, p):
        return int(torch.multinomial(p, 1, generator=self.rng))

    def decide(self, logits, token, q):
        """Return None for acceptance or a correction token for rejection."""
        if not self.sample:
            best = int(logits.argmax())
            return None if token == best else best
        p = logits.softmax(-1)
        if q is None:  # A deterministic lookup has all its mass on this token.
            q = torch.zeros_like(p)
            q[token] = 1
        if torch.rand((), generator=self.rng) < min(1.0, float(p[token] / q[token])):
            return None
        residual = (p - q).clamp_min(0)
        return self.draw(residual / residual.sum())

    def emit(self, token):
        self.tokens.append(token)
        self.remaining = 0 if token == self.eos else self.remaining - 1

    @torch.inference_mode()
    def step(self, candidates, distributions=None):
        if not self.remaining:
            raise ValueError("already finished")
        if distributions is None:
            distributions = [None] * len(candidates)
        if len(distributions) != len(candidates):
            raise ValueError("one distribution per candidate")
        base = len(self.tokens)
        candidates = list(candidates[:self.remaining])
        row = ([] if self.pending is None else [self.pending]) + candidates
        scores = self.model(torch.tensor([row]), caches=self.cache)[0] if row else []
        # Align each candidate with the logits immediately BEFORE its input.
        if self.pending is None:
            scores = [self.first, *scores]
        self.pending = None

        accepted, correction = 0, None
        for i, token in enumerate(candidates):
            correction = self.decide(scores[i], token, distributions[i])
            if correction is not None:
                break
            self.emit(token)
            accepted += 1
            if not self.remaining:
                break

        for layer in self.cache:
            layer.truncate(base + accepted)
        if self.remaining:
            if correction is None:  # Full acceptance or an empty proposal.
                last = scores[-1]
                correction = self.draw(last.softmax(-1)) if self.sample else int(last.argmax())
            self.emit(correction)
            if self.remaining:
                self.pending = correction
        return accepted, self.tokens[base:]


if __name__ == "__main__":
    torch.set_num_threads(1)
    target = tiny()
    prompt = [1, 2, 3]
    expected = greedy(target, prompt, 7)
    verifier = Verifier(target, prompt, 7)
    # Script a rejection, full acceptance and a lookup miss, regardless of weights.
    wrong = (expected[1] + 1) % target.vocab_size
    for guesses in ([expected[0], wrong, 0], expected[2:4], [], expected[6:]):
        accepted, emitted = verifier.step(guesses)
        print("accepted", accepted, "emitted", emitted,
              "cached", verifier.cache[0].length, "pending", verifier.pending)
    assert verifier.tokens == prompt + expected
