"""Non-overlapping phase timings for native text and vision policy updates."""

from collections import Counter
from time import perf_counter


class TrainingProfile:
    """Keep the last step and session totals, never tensors or a history of events."""

    def __init__(self, device='cpu'):
        self.device = device
        self.cuda = None
        if str(device).startswith('cuda'):
            import torch

            self.cuda = torch.cuda
        self.steps = 0
        self.total_tokens = 0
        self.totals = Counter()
        self.marks = []
        self.generated = 0

    def phase(self, name):
        if self.cuda is None:
            stamp = perf_counter()
        else:
            stamp = self.cuda.Event(enable_timing=True)
            stamp.record(self.cuda.current_stream(self.device))
        self.marks.append((name, stamp))

    def finish(self, scoring_limit):
        # Record on the training stream. Never synchronize between individual phases.
        self.phase('end')
        if self.cuda is not None:
            self.marks[-1][1].synchronize()
        durations = Counter()
        for (name, start), (_, end) in zip(self.marks, self.marks[1:]):
            elapsed = start.elapsed_time(end) if self.cuda is not None else (end - start) * 1000
            durations[name] += elapsed
        self.marks.clear()
        self.steps += 1
        self.totals.update(durations)
        self.total_tokens += self.generated
        last = self._summary(durations, self.generated, 1)
        self.generated = 0
        return {
            'steps': self.steps,
            'last': last,
            'mean': self._summary(self.totals, self.total_tokens, self.steps),
            'scoring_limit': scoring_limit,
            'peak_allocated_mib': self.cuda.max_memory_allocated(self.device) / 2**20 if self.cuda else None,
        }

    @staticmethod
    def _summary(durations, tokens, steps):
        phases = {name: ms / steps for name, ms in durations.items()}
        return {
            'phases_ms': phases,
            'tokens_per_second': tokens * 1000 / durations['generate'] if durations['generate'] else None,
        }
