"""Time DPO scoring and backward on a local Qwen-compatible LoRA model."""

import argparse
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='Local path or cached HF identifier (q_proj/v_proj required)')
    parser.add_argument('--gpu-id', type=int, default=0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'models-at-home')]
    if not 0 <= args.gpu_id < torch.cuda.device_count():
        parser.error('Choose an available CUDA device')
    torch.cuda.set_device(args.gpu_id)
    if not torch.cuda.is_bf16_supported():
        parser.error('This benchmark requires BF16')
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from backend.services.posttraining.algorithms.dpo import DPOLoss
    from backend.services.trainers.policy import scoring_inputs, selected_log_probs

    torch.manual_seed(9)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), args.model)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16
    ).cuda()
    adapter = LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'], lora_dropout=0)
    model = get_peft_model(base, adapter).train()
    objective = DPOLoss(model, None)
    vocab = min(base.config.vocab_size, 20000)
    prompt = {'input_ids': torch.randint(vocab, (1, 256), device='cuda')}
    responses = torch.randint(vocab, (2, 64), device='cuda')

    def score(width):
        return torch.cat(
            [
                selected_log_probs(model, scoring_inputs(prompt, part.unbind()), 64)
                for part in responses.split(width)
            ]
        )

    with torch.no_grad(), model.disable_adapter():
        cached = score(2).cpu()

    def backward(width, reuse):
        model.zero_grad(set_to_none=True)
        if reuse:
            ref = cached.cuda()
        else:
            with torch.no_grad(), model.disable_adapter():
                ref = score(width)
        current = score(width)
        batch = SimpleNamespace(action_mask=torch.ones_like(current), log_probs_ref=ref)
        loss, _ = objective(current, batch)
        loss.backward()
        return loss.detach()

    for label, width, reuse in [('serial', 1, False), ('paired', 2, False), ('cache hit', 2, True)]:
        for _ in range(3):
            backward(width, reuse)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(11):
            start = time.perf_counter()
            loss = backward(width, reuse)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        # With untrained LoRA the student and reference must still coincide.
        torch.testing.assert_close(loss, torch.tensor(2.0, device='cuda').log())
        peak = torch.cuda.max_memory_allocated() / 2**20
        print(f'{label}: median {statistics.median(times):.2f} ms, peak {peak:.1f} MiB')


if __name__ == '__main__':
    main()
