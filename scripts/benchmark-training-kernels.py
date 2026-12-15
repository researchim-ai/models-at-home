"""Measure synthetic training operations without downloading any weights."""

import argparse
import inspect
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def measure(label, operation, repeats=100, *, cuda=False):
    for _ in range(8):
        operation()
    samples = []
    for _ in range(7):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            operation()
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / repeats)
    print(f'{label}: {statistics.median(samples):.2f} µs')


def benchmark_targets(size):
    from backend.services.vla_data import normalized_targets

    rows = [
        {'state': np.ones(7, np.float32), 'actions': np.ones((1 + i % 8, 7), np.float32)}
        for i in range(size)
    ]
    stats = {key: {'mean': [0.2] * 7, 'std': [0.3] * 7} for key in ('state', 'action')}
    config = {'action_dim': 7, 'action_horizon': 8, 'action_type': 'continuous'}
    measure(f'VLA targets ({size})', lambda: normalized_targets(rows, config, stats))


def benchmark_grpo():
    from homellm.training.rl.loss import GRPOLoss

    x = torch.randn(1, 256, device='cuda', requires_grad=True)
    batch = SimpleNamespace(
        action_log_probs=x.detach() - 0.01,
        advantages=torch.ones(1, 1, device='cuda'),
        action_mask=torch.ones_like(x),
        log_probs_ref=x.detach() + 0.1,
    )
    objective = GRPOLoss(kl_weight=0.04)
    # Allow comparisons with older revisions that always compute full diagnostics.
    options = (
        {'compact_metrics': True}
        if 'compact_metrics' in inspect.signature(objective.forward).parameters
        else {}
    )

    def step():
        x.grad = None
        loss, _ = objective(x, batch, **options)
        loss.backward()

    measure('GRPO loss + backward', step, cuda=True)


class Head(torch.nn.Module):
    """Project token embeddings directly, excluding transformer layer costs."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(32768, 512)
        self.proj = torch.nn.Linear(512, 32768, bias=False)

    def forward(self, input_ids, use_cache=False, logits_to_keep=0):
        return SimpleNamespace(logits=self.proj(self.emb(input_ids)[:, -logits_to_keep:]))


def benchmark_head():
    from backend.services.trainers.policy import selected_log_probs

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Head().to(device='cuda', dtype=dtype)
    inputs = {'input_ids': torch.randint(32768, (1, 1152), device='cuda')}

    def step():
        model.zero_grad(set_to_none=True)
        selected_log_probs(model, inputs, 128).mean().backward()

    measure(f'LM head + backward ({dtype})', step, 15, cuda=True)
    torch.cuda.reset_peak_memory_stats()
    step()
    print(f'Peak GPU allocation: {torch.cuda.max_memory_allocated() / 2**20:.2f} MiB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id', type=int, help='Also measure GRPO and LM head on this CUDA device')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'models-at-home')]
    torch.set_num_threads(2)
    torch.manual_seed(42)
    for size in (8, 64):
        benchmark_targets(size)
    if args.gpu_id is not None:
        if not 0 <= args.gpu_id < torch.cuda.device_count():
            parser.error('Choose an available CUDA device or omit --gpu-id for CPU only')
        torch.cuda.set_device(args.gpu_id)
        print(torch.cuda.get_device_name())
        benchmark_grpo()
        benchmark_head()


if __name__ == '__main__':
    main()
