"""Lesson 1. Decide who runs, paying separately for memory and compute."""
from collections import deque
from dataclasses import dataclass, field
from math import ceil

import torch

from learning.tiny import greedy, tiny


@dataclass(eq=False)
class Job:
    name: str
    tokens: list[int]
    limit: int
    credit: int
    generated: list[int] = field(default_factory=list)
    cache: list | None = None
    state: str = "waiting"


class Scheduler:
    def __init__(self, model, blocks=6, width=2, slots=2, budget=3):
        if min(blocks, width, slots, budget) < 1:
            raise ValueError("positive budgets required")
        self.model, self.blocks, self.width = model, blocks, width
        self.slots, self.budget = slots, budget
        self.waiting, self.active = deque(), deque()
        self.used = 0

    def submit(self, name, prompt, count):
        total = len(prompt) + count
        credit = ceil(total / self.width)
        if not prompt or count < 1 or total > self.model.config.max_seq_len or credit > self.blocks:
            raise ValueError("invalid or impossible job")
        job = Job(name, list(prompt), count, credit)
        self.waiting.append(job)
        return job

    def cancel(self, job):
        if job.state == "waiting":
            self.waiting.remove(job)
        elif job.state == "running":
            self.active.remove(job)
            self.used -= job.credit
            job.cache = None
        else:
            return
        job.state = "cancelled"

    def plan(self):
        while self.waiting and len(self.active) < self.slots:
            job = self.waiting[0]
            if self.used + job.credit > self.blocks:
                break
            self.waiting.popleft()
            self.used += job.credit
            job.state = "running"
            job.cache = self.model.make_kv_caches(1, len(job.tokens) + job.limit)
            self.active.append(job)

        remaining, work = self.budget, []
        for job in self.active:
            start = job.cache[0].length
            chunk = job.tokens[start:start + remaining]
            work.append((job, torch.tensor([chunk])))
            remaining -= len(chunk)
            if not remaining:
                break
        return work

    def forward(self, work):
        # Start with one call per job. Lesson 4 replaces this method.
        return [self.model(ids, caches=job.cache)[0, -1] for job, ids in work]

    @torch.inference_mode()
    def step(self):
        work = self.plan()
        if not work:
            return []
        trace = []
        for (job, ids), logits in zip(work, self.forward(work)):
            self.active.popleft()
            token = None
            if job.cache[0].length == len(job.tokens):
                token = int(logits.argmax())
                job.tokens.append(token)
                job.generated.append(token)
            trace.append((job.name, ids.shape[1], token))
            if len(job.generated) == job.limit:
                self.used -= job.credit
                job.state, job.cache = "finished", None
            else:
                self.active.append(job)
        return trace


if __name__ == "__main__":
    torch.set_num_threads(1)
    scheduler = Scheduler(tiny(), blocks=4, budget=2)
    a = scheduler.submit("A", [1, 2, 3], 2)
    b = scheduler.submit("B", [4], 1)
    c = scheduler.submit("C", [5], 2)
    while trace := scheduler.step():
        print(trace, "credits after step", scheduler.used)
    for job in (a, b, c):
        assert job.generated == greedy(scheduler.model, job.tokens[:-job.limit], job.limit)
