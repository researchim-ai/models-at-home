"""Exercise Studio training and frozen evaluation through the API. Downloads require --download."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', default='ijepa', help='Studio method ID, meta-image or meta-video')
    parser.add_argument('--gpu', type=int, help='Use a CUDA device instead of CPU')
    parser.add_argument('--download', action='store_true', help='Download pinned Meta weights into the HF cache')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mah-evaluation-') as workspace:
        os.environ['MODELS_AT_HOME_ROOT'] = workspace
        from backend.api import app
        client = TestClient(app)

        def post(path, **cfg):
            response = client.post('/api/' + path, json=cfg)
            response.raise_for_status()
            return response.json()['id']

        def wait(path, key):
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if path == 'models/downloads':
                    row = client.get('/api/models/downloads/' + key).json()
                else:
                    row = next(r for r in client.get('/api/' + path).json() if r['id'] == key)
                if row['status'] in ('completed', 'ready'):
                    return
                if row['status'] in ('error', 'cancelled', 'stopped'):
                    raise RuntimeError(row.get('error') or row['status'])
                time.sleep(.5)
            if path != 'models/downloads':
                post_stop = client.post(f'/api/{path}/{key}/stop')
                post_stop.raise_for_status()
            raise TimeoutError(path)

        hardware = dict(device='cpu') if args.gpu is None else dict(device='cuda',gpu=args.gpu)
        spec = client.get('/api/jepa/encoders').json().get(args.encoder)
        if spec:
            encoder = args.encoder
            if args.download:
                key = post('models/downloads', repo_id=spec['repo'], revision=spec['revision'], start=True)
                wait('models/downloads', key)
        else:
            encoder = post('jepa/jobs', method=args.encoder, steps=4, **hardware)
            wait('jepa/jobs', encoder)

        key = post('jepa/evaluations', encoder=encoder, previews=True, **hardware)
        wait('jepa/evaluations', key)
        url = '/api/jepa/evaluations/' + key
        report = client.get(url + '/report').json()
        assert report['train'] == 24 and report['test'] == 12
        assert client.get(url+'/preview/24').content.startswith(b'\xff\xd8')
        with np.load(BytesIO(client.get(url + '/features').content), allow_pickle=False) as data:
            assert data['features'].shape == (36, report['dimension'])
            test = data['split'] == 'test'
            scaled = (data['features'][test] - data['center']) / data['scale']
            prediction = data['classes'][(scaled @ data['weight'].T + data['bias']).argmax(1)]
            assert prediction.tolist() == [p['linear'] for p in report['points'] if p['split']=='test']
        print('PASS', args.encoder, report['dimension'], 'features, accuracy on synthetic colors',
              {key: round(report[key]['accuracy'],4) for key in ('linear','knn')})


if __name__ == '__main__':
    main()
