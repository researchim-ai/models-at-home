import json
import time
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from backend.routes import jepa
from backend.services.jepa.model import build, Encoder, tube_indices, sigreg
from backend.services.jepa.runtime import samples, train


@pytest.mark.parametrize('name', jepa.METHODS)
def test_objective_and_export(name, tmp_path):
    c = jepa.Recipe(method=name, steps=3, batch_size=4).settings()
    torch.manual_seed(c['seed'])
    initial = build(c).encoder.patch.weight.detach()
    encoder, history = train(c, build, tmp_path)
    assert not torch.equal(initial, encoder.patch.weight)
    assert len(history) == 3 and history[-1]['spread'] > 0
    restored = Encoder(c['frames'], c['family']).eval()
    restored.load_state_dict(load_file(tmp_path/'encoder.safetensors'))
    x = torch.randn(2, c['frames'], 3, 64, 64)
    with torch.no_grad():
        assert restored(x).shape == (2, 64)
        torch.testing.assert_close(restored(x), encoder(x))


def test_tubes_and_ema():
    visible, hidden = tube_indices(4, 7, 'cpu')
    assert set(visible.tolist()).isdisjoint(hidden.tolist())
    assert len(visible) + len(hidden) == 256
    assert (torch.bincount(hidden % 64).unique().tolist()) == [0, 4]
    model = build(jepa.Recipe().settings())
    assert not any(p.requires_grad for p in model.teacher.parameters())
    initial = model.teacher.position.clone()
    with torch.no_grad():
        model.encoder.position.add_(1)
    model.update_teacher(.95)
    torch.testing.assert_close(model.teacher.position, initial + .05)


def test_causal_attention_and_gaussian():
    torch.manual_seed(1)
    model = Encoder(4, 'causal').eval()
    x = torch.randn(2, 4, 3, 64, 64)
    with torch.no_grad():
        y = model(x, levels=True)[-1]
        x[:, 2:] += 1
        z = model(x, levels=True)[-1]
    torch.testing.assert_close(y[:, :128], z[:, :128])
    assert not torch.allclose(y[:, -1], z[:, -1])
    features = torch.randn(3, 64, 32)
    assert sigreg(features) < sigreg(torch.zeros_like(features))


def test_video_boundaries(tmp_path):
    c = jepa.Recipe(dataset_path=str(tmp_path), method='dense', source='folder', batch_size=2).settings()
    for name in ('a', 'b'):
        clip = tmp_path / name
        clip.mkdir()
        for idx in range(7):
            Image.new('RGB', (12, 12)).save(clip/f'{idx}.png')
    clips = samples(c)
    assert len(clips) == 2 and all(len(set(p.parent for p in clip)) == 1 for clip in clips)
    assert train(c, build, probe=True)['samples'] == 2


def test_api(client, tmp_path, monkeypatch):
    monkeypatch.setattr(jepa, 'PROJECT_ROOT', tmp_path)
    path = '/api/jepa'
    assert client.get(path+'/catalog').json().keys() == jepa.METHODS.keys()
    for bad in [dict(method='unknown'), dict(source='folder'), dict(steps=0), dict(batch_size=1)]:
        assert client.post(path+'/jobs', json=bad).status_code == 422
    config = dict(method='dense', steps=2, batch_size=2)
    result = client.post(path+'/preflight', json=config)
    assert result.status_code == 200 and result.json()['loss'] > 0, result.text
    key = client.post(path+'/jobs', json=config).json()['id']
    for _ in range(300):
        row = client.get(path+'/jobs').json()[0]
        if row['status'] in ('completed','error'):
            break
        time.sleep(.1)
    assert row['status'] == 'completed', row
    assert len(client.get(path+'/jobs/'+key).json()['history']) == 2


    from io import BytesIO
    from zipfile import ZipFile
    import subprocess
    import sys

    response = client.get(path+'/jobs/'+key+'/encoder')
    with ZipFile(BytesIO(response.content)) as archive:
        archive.extractall(tmp_path / 'export')
    image = tmp_path / 'test.png'
    Image.new('RGB', (32, 32)).save(image)
    vector = subprocess.check_output([sys.executable, 'embed.py', *([str(image)]*4)], cwd=tmp_path / 'export')
    assert len(json.loads(vector)) == 64


@pytest.mark.parametrize('name', jepa.METHODS)
def test_notebook(tmp_path, monkeypatch, name):
    import nbformat
    monkeypatch.chdir(tmp_path)
    notebook = jepa.notebook(jepa.Recipe(method=name, steps=2), 'en')
    nbformat.validate(notebook)
    ns = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            exec(cell['source'], ns)
    assert len(ns['history']) == 2
