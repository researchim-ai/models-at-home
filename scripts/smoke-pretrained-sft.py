"""Offline CUDA release check using a local chat checkpoint and GSM8K train parquet."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    if args.steps < 2 or args.gpu < 0:
        parser.error('Expected at least two steps and a nonnegative GPU index')
    with tempfile.TemporaryDirectory(prefix='mah-real-sft-') as folder:
        os.environ.update(MODELS_AT_HOME_ROOT=folder, HF_HUB_OFFLINE='1',
                          CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                          MAH_LLM_PYTHON=sys.executable)
        run_check(args, Path(folder))


def run_check(args, root):
    import pyarrow.parquet as pq
    from fastapi.testclient import TestClient
    from backend.api import app
    from backend.services import processes

    records = next(pq.ParquetFile(args.data).iter_batches(
        batch_size=args.steps + 1, columns=['question', 'answer'])).to_pylist()
    if len(records) <= args.steps:
        raise ValueError('Need one example per step and a held-out question')
    question = records.pop()['question']
    data = root / 'train.jsonl'
    with data.open('w', encoding='utf8') as stream:
        for record in records:
            messages = [{'role': 'user', 'content': record['question']},
                        {'role': 'assistant', 'content': record['answer']}]
            print(json.dumps({'messages': messages}), file=stream)
    halfway = args.steps // 2
    settings = dict(stage='sft', model_path=str(args.model.resolve()), dataset_path=str(data),
                    training_backend='models-at-home', tuning_method='lora', use_lora=True,
                    merge_lora=False, lora_r=8, lora_alpha=16, lora_target_modules=['q_proj','v_proj'],
                    batch_size=1, gradient_accumulation=1, max_steps=halfway, warmup_steps=2,
                    learning_rate=1e-4, save_every=halfway, log_every=1, mixed_precision='bf16',
                    gpu_ids=[args.gpu], seq_len=512, sft_max_seq_length=512)

    def complete(response, target):
        if not response.is_success:
            raise RuntimeError(response.text)
        identifier = response.json()['run_id']
        run = root / '.runs' / identifier
        print('Training to step', target, flush=True)
        try:
            deadline = time.monotonic() + 1800
            while processes.is_running(run):
                if time.monotonic() > deadline:
                    raise TimeoutError('Training exceeded 30 minutes')
                time.sleep(1)
            state = client.get('/api/training/runs/' + identifier).json()
            if state['status'] != 'completed':
                raise RuntimeError((run / 'stderr.log').read_text()[-4000:])
            metrics = json.loads((run / 'metrics.json').read_text())
            losses = metrics['loss_history']
            assert metrics['current_step'] == target and losses and all(map(math.isfinite, losses))
            print('PASS', target, 'last loss', losses[-1], flush=True)
            return identifier, Path(state['config']['output_dir']) / 'final_model'
        finally:
            if processes.is_running(run):
                processes.stop(run)

    with TestClient(app) as client:
        identifier, _ = complete(client.post('/api/training/start', json=settings), halfway)
        _, final = complete(client.post(f'/api/training/runs/{identifier}/continue',
                                        json={'max_steps': args.steps}), args.steps)

    import torch
    from safetensors.torch import load_file
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    weights = load_file(str(final / 'adapter_model.safetensors'))
    assert all(torch.isfinite(t).all() for t in weights.values())
    assert any('lora_B' in k and t.count_nonzero() for k, t in weights.items())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map='cuda:0'), final).eval()
    tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': question}],
                                           add_generation_prompt=True, return_tensors='pt',
                                           return_dict=True).to('cuda:0')
    with torch.inference_mode():
        output = model.generate(**tokens, do_sample=False, max_new_tokens=32)
    assert tokenizer.decode(output[0, tokens.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print('PASS adapter reload and non-empty generation on held-out question')


if __name__ == '__main__':
    main()
