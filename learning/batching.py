"""Lesson 4. Rebuild a ragged batch on every tick of the scheduler."""
import torch

from learning.scheduler import Scheduler
from learning.tiny import greedy, tiny


class Continuous(Scheduler):
    def forward(self, work):
        model = self.model
        sizes = [ids.shape[1] for _, ids in work]
        starts = [job.cache[0].length for job, _ in work]
        positions = [torch.arange(s, s + n) for s, n in zip(starts, sizes)]
        x = model.token_embedding(torch.cat([ids for _, ids in work], dim=1))

        for i, block in enumerate(model.layers):
            attn = block.attention
            h = block.attention_norm(x)
            q = attn.Wq(h)
            k, v = attn.Wkv(h).chunk(2, dim=-1)

            # Each slice sees only its own history, even for a one-token decode.
            pieces = []
            offset = 0
            for (job, _), size, pos in zip(work, sizes, positions):
                span = slice(offset, offset + size)
                pieces.append(attn._attention(q[:, span], k[:, span], v[:, span], pos, job.cache[i]))
                offset += size
            x = x + attn.Wo(torch.cat(pieces, dim=1))
            x = x + block.ffn(block.ffn_norm(x))

        last = torch.tensor(sizes).cumsum(0) - 1
        return model.lm_head(model.final_norm(x[:, last]))[0]


if __name__ == "__main__":
    torch.set_num_threads(1)
    server = Continuous(tiny(), blocks=8, budget=4)
    a = server.submit("A", [1, 2], 4)
    b = server.submit("B", [3], 1)
    print("tick 1", server.step())
    c = server.submit("C", [4, 5, 6, 7], 2)
    tick = 2
    while trace := server.step():
        print("tick", tick, trace)
        tick += 1
    for job in (a, b, c):
        assert job.generated == greedy(server.model, job.tokens[:-job.limit], job.limit)
