"""Portable, opt-in notebook execution, integrity and privacy checks."""

import json
from pathlib import Path

import nbformat
import pytest

from backend.services.pipeline_notebook import build
from backend.services.pipeline_notebook.inputs import LIMIT, capture

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def test_embedded_run_all_without_original_input(client, workspace, monkeypatch):
    from IPython.core.interactiveshell import InteractiveShell

    data = workspace / 'datasets' / 'questions.jsonl'
    data.write_text('{"prompt":"2+2","reference":"4","candidates":["3","4"]}\n')
    body = {'method': 'best_of_n', 'dataset': str(data), 'source': 'file', 'device': 'cpu'}
    endpoint = '/api/training/notebook/selection'
    normal = client.post(endpoint, json=body).json()
    assert normal['metadata']['studio']['embedded_bytes'] == 0
    assert normal['metadata']['studio']['run_all'] is False
    response = client.post(endpoint + '?run_all=true&include_data=true', json=body)
    assert response.status_code == 200, response.text[:200]
    book = response.json()
    nbformat.validate(book)
    studio = book['metadata']['studio']
    assert studio['embedded_bytes'] == data.stat().st_size
    assert studio['run_all']
    assert str(data) not in response.text
    data.rename(workspace / 'stored.jsonl')
    monkeypatch.chdir(workspace)
    shell = InteractiveShell(user_ns={})
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            shell.run_cell(cell['source']).raise_error()
    output = shell.user_ns['result']
    assert json.loads((output / 'metrics.json').read_text())['accepted'] == 1
    assert (output / 'inputs/dataset/data.jsonl').read_bytes() == (
        workspace / 'stored.jsonl'
    ).read_bytes()
    assert json.loads((output / 'environment.json').read_text()) == studio['environment']
    shell.user_ns['config']['seed'] += 1
    with pytest.raises(ValueError, match='mismatch: config'):
        shell.user_ns['pipeline']('check')
    shell.user_ns['config']['seed'] -= 1
    shell.user_ns['files']['driver.py'][0] += '\n# edited'
    with pytest.raises(ValueError, match='mismatch: driver.py'):
        shell.user_ns['pipeline']('check')


@pytest.mark.parametrize('arch', ['rssm', 'latent_gru'])
def test_world_portable_architectures(client, arch):
    data = EXAMPLES / 'world-models'
    body = {
        'dataset_path': str(data / 'train.jsonl'),
        'val_data_path': str(data / 'validation.jsonl'),
        'state_dim': 2,
        'architecture': arch,
        'device': 'cpu',
        'max_steps': 2,
    }
    response = client.post('/api/training/notebook/world?include_data=true', json=body)
    assert response.status_code == 200
    book = response.json()
    nbformat.validate(book)
    info = book['metadata']['studio']
    assert 'backend/services/world_training.py' in info['sha256']
    assert 'backend/services/launch_provenance.py' in info['sha256']
    assert info['embedded_bytes'] > sum(p.stat().st_size for p in data.glob('*.jsonl'))
    assert all(len(cell['source']) <= 100000 for cell in book['cells'])
    assert client.post('/api/notebooks/validate', json={'notebook': book}).is_success


def test_reject_unsafe_or_oversized_embed(workspace):
    folder = workspace / 'datasets'
    path = folder / 'records.jsonl'
    path.write_text('{"image":"../private.png"}')
    with pytest.raises(ValueError, match='relative'):
        capture({'dataset_path': str(path)}, True, 'vla')
    extra = workspace / 'outside.jsonl'
    extra.write_text('{}')
    with pytest.raises(ValueError, match='Only Studio'):
        capture({'dataset_path': str(extra)}, True, 'llm')
    with path.open('wb') as stream:
        stream.truncate(LIMIT + 1)
    with pytest.raises(ValueError, match='16 MiB'):
        capture({'dataset_path': str(path)}, True, 'llm')


def test_record_package_lock_and_reject_drift(workspace):
    import platform
    import sys

    from backend.services.pipeline_notebook.environment import setup

    lock = {
        'system': sys.platform,
        'machine': platform.machine(),
        'python': platform.python_version(),
        'packages': {'pydantic': '0.0.0'},
        'missing': [],
    }
    with pytest.raises(RuntimeError, match='Restore pinned packages'):
        exec(setup(lock, True), {})  # noqa: S102 - trusted notebook template
    path = workspace / 'train.jsonl'
    path.write_text('{}')
    model = workspace / 'base'
    model.mkdir()
    book = build('llm', {'stage': 'grpo', 'dataset_path': str(path), 'model_path': str(model)})
    env = book['metadata']['studio']['environment']
    assert {'pydantic', 'torch', 'numpy', 'safetensors', 'transformers', 'peft', 'accelerate'} <= set(
        env['roots']
    )
    assert 'INSTALL_DEPENDENCIES = False' in next(
        c['source'] for c in book['cells'] if c['cell_type'] == 'code'
    )
    assert all('://' not in version for version in env['packages'].values())


def test_relocate_immutable_hub_snapshot_and_detect_replaced_weights(tmp_path, monkeypatch):
    import huggingface_hub

    from backend.services.pipeline_notebook.inputs import snapshots
    from backend.services.pipeline_notebook.runtime import MODEL_INPUTS

    folder = tmp_path / 'models--example--model' / 'snapshots' / ('a' * 40)
    folder.mkdir(parents=True)
    (folder / 'model.safetensors').write_bytes(b'123')
    (folder / 'token.txt.secret').write_bytes(b'secret')
    info = snapshots({'model_path': str(folder)})
    assert list(info['model_path']['files']) == ['model.safetensors']

    def downloaded(repo, revision, allow_patterns, local_files_only):
        assert repo == 'example/model' and revision == 'a' * 40 and local_files_only
        assert allow_patterns == ['model.safetensors']
        return str(folder)

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', downloaded)
    ns = {'Path': Path, 'snapshots': info, 'REQUIRE_MATCH': True, 'FETCH_MODELS': False}
    exec(MODEL_INPUTS, ns)  # noqa: S102 - trusted notebook template
    config = {'model_path': str(tmp_path / 'missing')}
    ns['resolve_models'](config)
    assert config['model_path'] == str(folder)
    (folder / 'model.safetensors').write_bytes(b'321')
    with pytest.raises(ValueError, match='Different model file'):
        ns['resolve_models'](config)


@pytest.mark.parametrize(('kind', 'stage'), [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
def test_export_every_registered_objective(kind, stage, workspace, monkeypatch):
    from PIL import Image

    from backend.routes.notebooks import _validate_notebook
    from backend.services.pipeline_notebook import builder
    from backend.services.pipeline_notebook.inputs import references
    from backend.services.posttraining import REGISTRY, objective_module

    # Package probing is covered separately. Exercise the real source bundles and import limits.
    monkeypatch.setattr(builder, 'environment', lambda kind, cfg: {})
    path = workspace / 'datasets' / 'tasks.jsonl'
    for key, obj in REGISTRY.items():
        row = obj.example_row(kind)
        for ref in references(row):
            Image.new('RGB', (8, 8), 'blue').save(path.parent / ref)
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        book = build(
            kind,
            {'model_path': 'base', 'dataset_path': str(path), 'stage': stage, 'grpo_algorithm': key},
            run_all=True,
            include_data=True,
        )
        _validate_notebook(book)
        info = book['metadata']['studio']
        assert info['objective'] == key
        assert objective_module(key).replace('.', '/') + '.py' in info['sha256']


def test_nested_blob_cache_uses_repository_lfs_digest(tmp_path):
    import hashlib

    from backend.services.pipeline_notebook.inputs import snapshots

    repo = tmp_path / 'models--example--model'
    snapshot = repo / 'snapshots' / ('a' * 40)
    snapshot.mkdir(parents=True)
    (repo / 'blobs').mkdir()
    storage = tmp_path / ('f' * 64)
    storage.write_bytes(b'actual model')
    sha = hashlib.sha256(storage.read_bytes()).hexdigest()
    try:
        (repo / 'blobs' / sha).symlink_to(storage)
        (snapshot / 'model.safetensors').symlink_to('../../blobs/' + sha)
    except OSError:
        pytest.skip('Creating symbolic links is unavailable')
    info = snapshots({'model_path': str(snapshot)})
    assert info['model_path']['files']['model.safetensors']['sha256'] == sha
