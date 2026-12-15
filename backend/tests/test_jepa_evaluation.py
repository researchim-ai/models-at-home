"""Numerical, isolation and real worker contracts for the JEPA evaluation tab."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest
import torch

from backend.routes import jepa
from backend.services.jepa.catalog import PRETRAINED
from backend.services.jepa.evaluation import analyze, dataset, evaluate, extractor
from backend.services.jepa.runtime import train
from backend.services.jepa.model import build
from backend.services.model_downloads import plan


def test_pca_and_classifiers_fit_train_only():
    rows = [('train', 'a', 'a1', None), ('train', 'a', 'a2', None),
            ('train', 'b', 'b1', None), ('train', 'b', 'b2', None),
            ('test', 'a', 'a3', None), ('test', 'b', 'b3', None)]
    x = torch.tensor([[2.,0,0], [1.,0,0], [0,2.,0], [0,1.,0], [3.,0,0], [0,3.,0]])
    torch.manual_seed(42)
    original = analyze(x, rows, ['a','b'], 1)
    assert original['knn']['confusion'] == original['linear']['confusion'] == [[1,0],[0,1]]
    assert original['points'][-2]['nearest'] == 'a1'
    x[-1] = torch.tensor([1.,0.,1e4])
    torch.manual_seed(42)
    shifted = analyze(x, rows, ['a','b'], 1)
    assert shifted['points'][:-1] == original['points'][:-1]
    assert shifted['variance'] == original['variance']
    assert shifted['knn']['confusion'] == [[1,0],[1,0]]
    assert shifted['knn']['balanced'] == .5


def test_grouped_frame_sampling_and_splits(tmp_path):
    cfg = dict(source='folder',dataset_path=str(tmp_path),frames=4,k=3)
    for i, split in enumerate(['train','test']):
        for j, cls in enumerate(['cat','dog']):
            for clip in range(2):
                directory = tmp_path/split/cls/str(clip)
                directory.mkdir(parents=True)
                for frame in range(7):
                    Image.new('RGB',(16,16),(i*100,j*100,clip*10+frame)).save(directory/f'{frame}.png')
    original = hashlib.sha256()
    rows, labels = dataset(cfg, original)
    changed = hashlib.sha256()
    Image.new('RGB',(16,16),(111,222,33)).save(rows[0][3][0])
    dataset(cfg, changed)
    assert changed.digest() != original.digest()
    assert labels == ['cat','dog'] and len(rows)==8
    assert [p.name for p in rows[0][3]] == ['0.png','2.png','4.png','6.png']
    with pytest.raises(ValueError,match='Reduce k'):
        dataset(dict(cfg,k=5))
    for src,dst in zip(rows[0][3],rows[4][3]):
        dst.write_bytes(src.read_bytes())
    with pytest.raises(ValueError,match='Duplicate'):
        dataset(cfg)


def test_hf_models_are_pinned_to_safetensors():
    for spec in PRETRAINED.values():
        manifest = plan(spec['repo'], spec['revision'])
        assert len(manifest['revision']) == 40
        assert set(manifest['patterns']) == {'config.json','model.safetensors','*preprocessor_config.json'}


@pytest.mark.parametrize('encoder', ['meta-image','meta-video'])
def test_transformers_adapter_from_offline_tiny_snapshot(tmp_path, monkeypatch, encoder):
    from transformers import (IJepaConfig, IJepaModel, ViTImageProcessor, VJEPA2Config, VJEPA2Model,
                              VJEPA2VideoProcessor)
    if encoder == 'meta-image':
        model = IJepaModel(IJepaConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                                       intermediate_size=64,image_size=32,patch_size=8))
        proc = ViTImageProcessor(size={'height':32,'width':32})
    else:
        model = VJEPA2Model(VJEPA2Config(hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
            pred_hidden_size=64, pred_num_hidden_layers=1, pred_num_attention_heads=4,
            crop_size=32,frames_per_clip=8,patch_size=8))
        proc = VJEPA2VideoProcessor(crop_size=32)
    model.save_pretrained(tmp_path)
    proc.save_pretrained(tmp_path)
    spec = PRETRAINED[encoder]
    monkeypatch.setitem(spec,'repo',str(tmp_path))
    encode = extractor(dict(encoder=encoder,device='cpu',frames=spec['frames']))
    with torch.no_grad():
        batch = encode([1,2])
        assert batch.shape == (2,model.config.hidden_size)
        assert torch.isfinite(batch).all() and not torch.equal(batch[0],batch[1])
        torch.testing.assert_close(batch[:1],encode([1]),atol=1e-5,rtol=1e-4)


def test_end_to_end_evaluation(client, monkeypatch, tmp_path):
    monkeypatch.setattr(jepa,'PROJECT_ROOT',tmp_path)
    path='/api/jepa/evaluations'
    assert client.post(path,json={'encoder':'../escape'}).status_code==400
    assert client.post(path,json={'encoder':'meta-image','k':0}).status_code==422
    assert client.post(path,json={'encoder':'meta-image','source':'folder'}).status_code==422
    cfg=jepa.Recipe(steps=2,batch_size=4).settings()
    run=tmp_path/'.jepa'/'trained'
    train(cfg,build,run)
    (run/'config.json').write_text(json.dumps(cfg))
    (run/'metrics.json').write_text('{"status":"completed"}')
    response=client.post(path,json={'encoder':'trained','k':3,'previews':True})
    assert response.status_code==200,response.text
    key=response.json()['id']
    for _ in range(400):
        row=client.get(path).json()[0]
        if row['status'] in ['error','completed']:
            break
        time.sleep(.1)
    assert row['status']=='completed',row
    report=client.get(f'{path}/{key}/report').json()
    assert row['protocol'] == report['protocol']
    assert row['linear'] == report['linear']['accuracy']
    assert report['dimension']==64 and report['settings']['k']==3
    assert report['train']==24 and report['test']==12
    features=client.get(f'{path}/{key}/features')
    with np.load(BytesIO(features.content),allow_pickle=False) as data:
        assert data['features'].shape==(36,64)
        assert data['names'].tolist()==[r['name'] for r in report['points']]
        normalized = (data['features'][24:] - data['center']) / data['scale']
        predicted = data['classes'][(normalized @ data['weight'].T + data['bias']).argmax(axis=1)]
        assert predicted.tolist() == [p['linear'] for p in report['points'][24:]]
        axes = (data['features'] - data['center']) @ data['pca'].T
        np.testing.assert_allclose(axes, [[p['x'], p['y']] for p in report['points']], atol=1e-5)
    assert client.get(f'{path}/{key}/preview/0').headers['content-type'] == 'image/jpeg'
    assert client.get(f'{path}/{key}/preview/36').status_code == 404
    assert client.get(f'{path}/{key}/config').status_code==422


def test_wrong_label_set(tmp_path):
    for i, split in enumerate(['train','test']):
        for j, label in enumerate(['cat','dog' if i else 'tree']):
            folder=tmp_path/split/label
            folder.mkdir(parents=True)
            Image.new('RGB',(12,12),(i,j,0)).save(folder/'pic.png')
    with pytest.raises(ValueError,match='same'):
        dataset(dict(frames=1,source='folder',dataset_path=tmp_path,k=1))


def test_stopping_evaluation_preserves_artifact_boundaries(client, monkeypatch, tmp_path):
    monkeypatch.setattr(jepa, 'PROJECT_ROOT', tmp_path)
    root = '/api/jepa/evaluations'
    key = client.post(root, json={'encoder':'meta-image'}).json()['id']
    assert client.post(f'{root}/{key}/stop').status_code == 200
    assert client.get(root).json()[0]['status'] == 'stopped'
    assert client.get(f'{root}/{key}/report').status_code == 409
    assert client.get(f'{root}/{key}/features').status_code == 409
    assert client.get(f'{root}/{key}/preview/0').status_code == 404
    assert client.get(f'/api/jepa/jobs/{key}').status_code == 404
