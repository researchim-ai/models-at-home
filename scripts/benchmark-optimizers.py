"""Offline comparison on a synthetic periodic next-token task, no pretrained weights."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import cross_entropy
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models-at-home'))
from homellm.training.factored import create_optimizer
from homellm.training.optimizers import MuonWithAuxAdam


def benchmark(name, device, steps):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=256, hidden_size=256, intermediate_size=768, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, use_cache=False,
        attention_dropout=0., max_position_embeddings=128)).to(device)
    options = dict(lr=.001, betas=(.9, .95), eps=1e-8, weight_decay=.01)
    if name == 'adamw':
        opt = torch.optim.AdamW(model.parameters(), **options)
    elif name == 'muon':
        opt = MuonWithAuxAdam(model.parameters(), named_params=list(model.named_parameters()),
                              lr=.001, muon_lr=.02, weight_decay=.01, adamw_eps=1e-8)
    else:
        opt = create_optimizer(model, dict(optimizer=name, galore_rank=32, galore_gap=20), **options)

    # Last batch is never used for updates. Every sequence repeats an independent 8-token motif.
    batches = torch.randint(0, 256, (steps + 1, 8, 8)).repeat(1, 1, 9)[:, :, :65].to(device)

    def loss(batch):
        logits = model(input_ids=batch[:, :-1]).logits
        return cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    # Warm up forward/backward without modifying weights or optimizer state.
    loss(batches[0]).backward()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        history = {0: loss(batches[-1]).item()}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    elapsed = 0.
    sync()
    start = time.perf_counter()
    for step in range(1, steps + 1):
        loss(batches[step - 1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == steps:
            sync()
            elapsed += time.perf_counter() - start
            with torch.no_grad():
                history[step] = loss(batches[-1]).item()
            start = time.perf_counter()
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
               for state in opt.state.values() for t in state.values() if torch.is_tensor(t)}
    return dict(optimizer=name, parameters=sum(p.numel() for p in model.parameters()),
                state_mib=sum(storage.values()) / 2**20, tokens_per_second=round(steps * 512 / elapsed),
                peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
                validation_loss=history)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    device = torch.device(args.device)
    print(json.dumps(dict(torch=torch.__version__, device=torch.cuda.get_device_name(device)
                          if device.type == 'cuda' else 'cpu', steps=args.steps,
                          results=[benchmark(name, device, args.steps)
                                   for name in ('adamw', 'muon', 'galore', 'adafactor')]),
                     allow_nan=False, indent=2))
