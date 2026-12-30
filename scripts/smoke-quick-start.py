"""Exercise the quick-start API offline using isolated data and a local CUDA checkpoint."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--recipe', choices=('chat', 'instruct', 'grpo'))
    parser.add_argument(
        '--free-gib', type=float, help='Cap reported free VRAM to exercise QLoRA selection'
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mah-quick-') as name:
        os.environ.update(
            MODELS_AT_HOME_ROOT=name,
            MAH_LLM_PYTHON=sys.executable,
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',
        )
        from fastapi.testclient import TestClient

        from backend.api import app
        from backend.services import processes

        if args.free_gib is not None:
            from backend.services import quick_start

            probe = quick_start.hardware

            def limited(root):
                state = probe(root)
                for gpu in state['gpus']:
                    if gpu['free_gib'] is not None:
                        gpu['free_gib'] = min(args.free_gib, gpu['free_gib'])
                return state

            quick_start.hardware = limited

        client = TestClient(app)

        def post(endpoint, payload):
            result = client.post('/api/training/quick/' + endpoint, json=payload)
            if not result.is_success:
                raise RuntimeError(result.text[:1000])
            return result.json()

        try:
            for recipe in [args.recipe] if args.recipe else ('chat', 'instruct', 'grpo'):
                path = post('example', {'recipe': recipe})['path']
                body = {
                    'recipe': recipe,
                    'model_path': str(args.model.resolve()),
                    'dataset_path': path,
                    'steps': args.steps,
                    'gpu': args.gpu,
                }
                plan = post('plan', body)
                assert not plan.get('issue'), plan
                print(recipe, plan['config']['tuning_method'], plan['gpu'], plan['memory'], flush=True)
                run = Path(name) / '.runs' / post('start', dict(body, id=plan['id']))['run_id']
                deadline = time.monotonic() + 600
                while processes.is_running(run):
                    if time.monotonic() > deadline:
                        raise TimeoutError(recipe)
                    time.sleep(0.5)
                metrics = json.loads((run / 'metrics.json').read_text())
                if metrics['status'] != 'completed':
                    raise RuntimeError((run / 'stderr.log').read_text()[-2500:])
                assert metrics['current_step'] == args.steps
                output = Path(json.loads((run / 'config.json').read_text())['output_dir'])
                adapter = output / 'final_model' / 'adapter_model.safetensors'
                if recipe == 'grpo':
                    print('reward std', metrics.get('reward_std_history'))
                    for samples in run.rglob('samples.jsonl'):
                        for line in samples.read_text().splitlines()[:5]:
                            row = json.loads(line)
                            print(row.get('rewards'), str(row)[:260])
                from safetensors import safe_open

                with safe_open(adapter, framework='numpy') as weights:
                    names = weights.keys()
                    assert any('lora_B' in k and weights.get_tensor(k).any() for k in names)
                    print('extra parameters', [k for k in names if 'lora_' not in k][:4])
                assert 0 < adapter.stat().st_size < (plan['adapter_max_mib'] + 1) * 2**20
                print(
                    'PASS',
                    recipe,
                    metrics['current_step'],
                    adapter.stat().st_size,
                    metrics['elapsed_seconds'],
                    'estimate next run',
                    post('plan', body)['seconds'],
                    flush=True,
                )
        finally:
            processes.shutdown()


if __name__ == '__main__':
    main()
