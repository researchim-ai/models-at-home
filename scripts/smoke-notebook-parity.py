"""Compare live Studio jobs with exported notebooks on local weights, without network access."""

import argparse
import json
import os
import sys
import tempfile
import time
from contextlib import chdir
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--recipe', choices=('chat', 'instruct', 'grpo'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mah-parity-') as name:
        os.environ.update(
            MODELS_AT_HOME_ROOT=name,
            MAH_LLM_PYTHON=sys.executable,
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',
        )
        import nbformat
        import torch
        from fastapi.testclient import TestClient
        from IPython.core.interactiveshell import InteractiveShell
        from safetensors.torch import load_file

        from backend.api import app
        from backend.services import processes

        shell = InteractiveShell.instance()
        client = TestClient(app)

        def post(endpoint, payload):
            result = client.post('/api/training/' + endpoint, json=payload)
            if not result.is_success:
                raise RuntimeError(result.text[:1000])
            return result.json()

        try:
            for recipe in [args.recipe] if args.recipe else ['chat', 'grpo']:
                path = post('quick/example', {'recipe': recipe})['path']
                body = {
                    'recipe': recipe,
                    'model_path': str(args.model.resolve()),
                    'dataset_path': path,
                    'steps': args.steps,
                    'gpu': args.gpu,
                }
                plan = post('quick/plan', body)
                assert not plan.get('issue'), plan
                nb = post('notebook/llm?run_all=true&include_data=true', plan['config'])
                nbformat.validate(nb)
                studio = Path(name) / '.runs' / post('quick/start', dict(body, id=plan['id']))['run_id']
                deadline = time.monotonic() + 600
                while processes.is_running(studio):
                    if time.monotonic() > deadline:
                        raise TimeoutError(recipe)
                    time.sleep(0.5)

                def read(run):
                    metrics = json.loads((run / 'metrics.json').read_text())
                    if metrics['status'] != 'completed':
                        raise RuntimeError((run / 'stderr.log').read_text()[-2500:])
                    cfg = json.loads((run / 'config.json').read_text())
                    adapter = Path(cfg['output_dir']) / 'final_model' / 'adapter_model.safetensors'
                    return cfg, metrics, load_file(adapter)

                original, first, a = read(studio)
                # Prove the notebook uses its embedded copy, not the original path.
                Path(path).rename(Path(name) / ('saved-' + recipe + '.jsonl'))
                with chdir(name):
                    for cell in nb['cells']:
                        if cell['cell_type'] == 'code':
                            shell.run_cell(cell['source']).raise_error()
                    assert shell.user_ns['START_TRAINING']
                    output = shell.user_ns['result']
                (run,) = output.glob('models-at-home/.runs/*/config.json')
                restored, second, b = read(run.parent)
                ignored = {'output_dir', 'experiment_name', 'run_id', 'ui_run_dir', 'started_at'}
                for key in ('data_path', 'dataset_path', 'grpo_dataset_path'):
                    if original.get(key):
                        assert (
                            Path(restored[key]).read_bytes()
                            == (Path(name) / ('saved-' + recipe + '.jsonl')).read_bytes()
                        )
                        ignored.add(key)
                changed = [
                    k
                    for k in set(original) | set(restored)
                    if k not in ignored and original.get(k) != restored.get(k)
                ]
                print('Differences', [(k, original.get(k), restored.get(k)) for k in changed])
                assert not changed, changed
                print('metrics', first['loss_history'], second['loss_history'])
                assert a.keys() == b.keys()
                assert any(torch.count_nonzero(v) for k, v in a.items() if 'lora_B' in k)
                delta = max((a[k] - b[k]).abs().max().item() for k in a)
                print('Adapter tensors', len(a), 'max abs difference', delta)
                assert delta == 0 and first['loss_history'] == second['loss_history']
                if recipe == 'grpo':
                    assert first['reward_history'] == second['reward_history']
                print('PASS', recipe)
        finally:
            processes.shutdown()


if __name__ == '__main__':
    main()
