"""Offline proof of serial training and aggregation in a temporary Studio workspace."""
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(directory):
    os.environ.update(MODELS_AT_HOME_ROOT=directory, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
                      HF_HUB_OFFLINE='1', MAH_PYTHON=sys.executable)
    from fastapi.testclient import TestClient
    from backend.api import app
    from backend.routes.lab import PROJECT_ROOT
    assert PROJECT_ROOT.resolve() == Path(directory).resolve()
    demo = ROOT / 'examples' / 'world-models'
    body = dict(kind='world', resource='cpu', memory_gib=.1, algorithms=['latent_gru'],
                seeds=[1, 2], learning_rates=[.001], preview=False,
                payload=dict(dataset_path=str(demo/'train.jsonl'), val_data_path=str(demo/'validation.jsonl'),
                             state_dim=2, action_dim=2, max_steps=3, batch_size=2))
    with TestClient(app) as client:
        response = client.post('/api/lab/series', json=body)
        assert response.is_success, response.text
        identifier = response.json()['series_id']
        assert client.put('/api/lab/queue',json={'enabled': True}).is_success
        for _ in range(120):
            result = client.get('/api/lab/series/'+identifier).json()
            statuses = [row['status'] for row in result['rows']]
            assert statuses.count('running') <= 1
            assert not set(statuses).intersection({'error','stopped','interrupted'}), result
            if statuses == ['completed','completed']:
                assert result['summary'][0]['count'] == 2 and result['summary'][0]['sd'] > 0, result
                print(result)
                return
            time.sleep(1)
        raise TimeoutError(result)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='mah-series-') as workspace:
        run(workspace)
