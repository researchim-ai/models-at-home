"""Run the actual queue with local weights and cached public benchmarks in a temporary workspace."""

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
    parser.add_argument('--backend', choices=['models-at-home', 'unsloth'], default='models-at-home')
    parser.add_argument('--interval', type=int, default=6)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--tasks', nargs='+', default=['arc_challenge', 'hellaswag'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-practice', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mah-agent-pipeline-') as name:
        root = Path(name)
        os.environ.update(
            MODELS_AT_HOME_ROOT=name,
            MAH_LAB_PYTHON=sys.executable,
            MAH_LLM_PYTHON=sys.executable,
            HF_HUB_OFFLINE='1',
            HF_DATASETS_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',
        )
        from fastapi.testclient import TestClient

        from backend.api import app
        from backend.services import processes
        from backend.services.lab import queue

        names = [
            'warehouse',
            'inventory',
            'calculator',
            'linked',
            'invoice',
            'dispatch',
            'pickup',
            'tracking',
        ]
        plan = {
            'model_path': str(args.model.resolve()),
            'gpu': args.gpu,
            'backend': args.backend,
            'seed': args.seed,
            'mix': [{'scenario': s, 'count': 8, 'validation': 1} for s in names],
            'interval': args.interval,
            'sft_steps': 64,
            'rounds': 3,
            'tasks': args.tasks,
            'limit': args.limit,
            'transfer': 3,
            'fade': not args.no_practice,
            'replay': not args.no_practice,
        }
        print('Plan', plan, flush=True)
        client = TestClient(app)
        try:
            response = client.post('/api/lab/agent-pipeline', json=plan)
            if not response.is_success:
                raise RuntimeError(response.text[:1500])
            assert len(response.json()['jobs']) == 3
            last = None
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                entries = queue.state(root)['entries']
                state = [r['status'] for r in entries]
                if state != last:
                    print(state, flush=True)
                    last = state
                for row in entries:
                    if row['status'] in {'error', 'interrupted', 'stopped'}:
                        print('Failed', row['agent_stage'], row['reason'])
                        if row['run_id']:
                            run = root / '.runs' / row['run_id']
                            for item in ('stderr.log', 'metrics.json', 'artifacts/result.json'):
                                if (run / item).is_file():
                                    print((run / item).read_text()[-1600:])
                        raise RuntimeError('Stage failed')
                if state == ['completed'] * 3:
                    break
                time.sleep(1)
            else:
                raise TimeoutError('Pipeline timeout')
            runs = [root / '.runs' / row['run_id'] for row in entries]
            configs = [json.loads((r / 'config.json').read_text()) for r in runs]
            for i in [1, 2]:
                assert (
                    Path(configs[i]['model_path']) == Path(configs[i - 1]['output_dir']) / 'final_model'
                )
            stats = json.loads((runs[1] / 'metrics.json').read_text())['policy_stats']
            assert len(stats['rounds']) == 2
            pairs = stats['transfer']['pairs']
            assert len(pairs) == 9
            summary = {
                'validation': [[r['step'], r['passed'], r['count']] for r in stats['history']],
                'transfer': {k: sum(p[k]['passed'] for p in pairs) for k in ('before', 'after')},
                'hidden': [r.get('hide_count', 0) for r in stats['rounds']],
                'retries': stats.get('practice', {}).get('draws', 0),
            }
            print('Training', json.dumps(summary), flush=True)
            result = client.get('/api/lab/jobs/' + entries[-1]['run_id']).json()['result']
            print('Benchmarks', json.dumps(result['rows']), flush=True)
            assert result['status'] == 'completed'
            assert {r['benchmark'] for r in result['rows']} == set(args.tasks)
            assert all(r['samples'] == args.limit for r in result['rows'])
            if not args.no_practice:
                assert summary['hidden'] == [32, 64]
        finally:
            queue.stop_scheduler(root)
            processes.shutdown()


if __name__ == '__main__':
    main()
