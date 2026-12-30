"""Run a short training workflow through Studio and a standalone IPython notebook."""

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
    parser.add_argument('model', nargs='?', type=Path)
    parser.add_argument(
        '--action',
        choices=['grid', 'FetchReach-v4', 'FetchPush-v4', 'FetchPickAndPlace-v4', 'FetchSlide-v4'],
    )
    parser.add_argument('--benchmark', action='append', help='Repeat for each cached lm-eval task')
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--backend', choices=['transformers', 'unsloth'], default='transformers')
    parser.add_argument('--vision', action='store_true')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.action:
        if args.model or args.vision or args.backend != 'transformers' or args.benchmark:
            parser.error('--action uses the native VLA policy on CPU')
    elif not args.model or (args.vision and args.benchmark):
        parser.error('Supply a local model. --benchmark requires a text model.')
    with tempfile.TemporaryDirectory(prefix='studio-flow-') as name:
        os.environ.update(
            MODELS_AT_HOME_ROOT=name,
            HF_HUB_OFFLINE='1',
            MAH_LLM_PYTHON=sys.executable,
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

        client = TestClient(app)

        def api(path, body=None):
            url = '/api/training/' + path
            response = client.get(url) if body is None else client.post(url, json=body)
            if not response.is_success:
                raise RuntimeError(response.text[:1500])
            return response.json()

        def wait(key):
            deadline = time.monotonic() + 500
            while time.monotonic() < deadline:
                run = api('workflows/runs/' + key)
                if not run['running']:
                    if run['status'] != 'completed':
                        log = Path(name) / '.pipelines' / key / 'stderr.log'
                        raise RuntimeError((run['metrics'], log.read_text()[-1400:]))
                    return run
                time.sleep(0.5)
            raise TimeoutError(key)

        req = (
            {
                'modality': 'vla',
                'environment': args.action,
                'demonstrations': 8,
                'sft_steps': 3,
                'policy_steps': 2,
                'episodes': 2,
                'group': 2,
                'horizon': 5,
            }
            if args.action
            else {
                'backend': args.backend,
                'model_path': str(args.model.resolve()),
                'sft_steps': 3,
                'policy_steps': 3,
                'holdout': 4,
                'gpu': args.gpu,
            }
        )
        if args.benchmark:
            req['benchmark'] = {'tasks': args.benchmark, 'limit': args.limit}
        if args.vision:
            req.update(
                modality='vlm',
                generator='counting',
                examples=24,
                holdout=2,
                sft_steps=2,
                policy_steps=4,
                sft_lr=2e-5,
            )
        summary = api('workflows/plan', req)
        summary['data'].pop('image', None)
        print(summary)
        book = api('notebook/workflow?run_all=true', {'request': req, 'id': summary['id']})
        nbformat.validate(book)
        if args.save:
            with args.save.open('x', encoding='utf-8') as stream:
                json.dump(book, stream, ensure_ascii=False, indent=1)
        try:
            job = api('workflows/start', dict(**req, id=summary['id']))
            run = wait(job['id'])
            for stage in ('sft', 'grpo'):
                print('Studio', stage, run['metrics']['completed'][stage])
            if not args.action:
                target = 'benchmark' if args.benchmark else 'evaluate'
                repeated = wait(api(f'workflows/runs/{job["id"]}/repeat/{target}', {})['id'])
                assert run['comparison'] == repeated['comparison']
                assert (
                    run['metrics']['completed']['grpo']['run_id']
                    == repeated['metrics']['completed']['grpo']['run_id']
                )
                if args.benchmark:
                    assert run['benchmark']['rows'] == repeated['benchmark']['rows']
                print('PASS repeat', target)
            with chdir(name):
                shell = InteractiveShell.instance()
                for cell in book['cells']:
                    if cell['cell_type'] == 'code':
                        shell.run_cell(cell['source']).raise_error()
                result = shell.user_ns['result'] / 'workflow'
                completed = json.loads((result / 'metrics.json').read_text())['completed']
            if args.action:
                original = run['metrics']['completed']
                assert completed['evaluate'] == original['evaluate']
                a, b = [
                    load_file(Path(r['grpo']['policy']) / 'policy.safetensors')
                    for r in (completed, original)
                ]
                assert a and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
                print('PASS identical simulator reports and policy tensors', len(a))
                return
            if args.benchmark:
                rows = json.loads((result / 'benchmark/result.json').read_text())['rows']
                assert rows and rows == run['benchmark']['rows']
                print('PASS identical benchmark rows', len(rows))
            assert run['comparison'] == json.loads((result / 'comparison.json').read_text())

            def weights(item):
                return load_file(Path(item['adapter']) / 'adapter_model.safetensors')

            for stage in ('sft', 'grpo'):
                a, b = weights(run['metrics']['completed'][stage]), weights(completed[stage])
                assert a.keys() == b.keys()
                differences = {
                    k: (a[k].float() - b[k].float()).abs().max().item()
                    for k in a
                    if not torch.equal(a[k], b[k])
                }
                if differences:
                    key = max(differences, key=differences.get)
                    raise AssertionError(
                        f'{stage}: {len(differences)}/{len(a)} tensors differ, max delta {differences[key]} at {key}'
                    )
                print('PASS', stage, len(a), 'identical tensors')
            a, b = weights(completed['sft']), weights(completed['grpo'])
            assert any(not torch.equal(a[key], b[key]) for key in a)
            policy = completed['grpo']
            assert policy['max_grad_norm'] > 0, policy
            print('PASS exact predictions', run['comparison']['scores'])
        finally:
            processes.shutdown()


if __name__ == '__main__':
    main()
