"""Integration boundaries between the API, worker registry and exported source cells."""
from typing import get_args

import pytest

from backend.routes.training import TrainingRequest
from backend.routes.vlm import VLMTrainingRequest
from backend.routes.vla import VLATrainingRequest
from backend.services.pipelines.stages import STAGES, stage_for
from backend.services.pipeline_notebook import sources
from backend.services.rewards import registry, token_f1
from backend.services.rewards.vision import reward_function


@pytest.mark.parametrize('kind,schema', [('llm', TrainingRequest), ('vlm', VLMTrainingRequest),
                                         ('vla', VLATrainingRequest)])
def test_stages_match_schema_worker_and_notebook(kind, schema, tmp_path):
    names = get_args(schema.model_fields['stage'].annotation)
    assert set(names) == {key for key, spec in STAGES.items() if spec.kind == kind}
    for name in names:
        spec = stage_for(kind, name)
        cmd = spec.command('python', tmp_path)
        assert spec.path.is_file() and cmd[1] == str(spec.path)
        assert ('--metrics' in cmd) == (name != 'grpo')
        assert ('--mode' in cmd) == (kind == 'vla')
        files, visible = sources(kind, dict(stage=name, parallel_mode='single', architecture='default',
                                             training_backend='transformers', grpo_algorithm='grpo'))
        worker = 'backend/services/' + spec.path.name
        assert worker in visible and worker in files
        assert any(path.endswith(spec.implementation.replace('.', '/') + '.py') for path in visible)
    with pytest.raises(ValueError):
        stage_for(kind, 'invalid')


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
def test_reward_catalog_and_export(client, workspace, kind, stage):
    catalog = client.get('/api/training/rewards/' + kind).json()
    assert any(row['id'] == 'token_f1' and row['native_only'] for row in catalog)
    data = workspace / 'sample.jsonl'
    data.write_text('{}')
    payload = dict(stage=stage, model_path='base', dataset_path=str(data), grpo_reward_fn='token_f1')
    response = client.post('/api/training/notebook/' + kind, json=payload)
    assert response.status_code == 200, response.text[:200]
    assert any(cell['source'].startswith('%%studio_source backend/services/rewards/token_f1.py')
               and not cell['metadata'].get('jupyter', {}).get('source_hidden')
               for cell in response.json()['cells'])
    route = 'training' if kind == 'llm' else 'vlm'
    bad = client.post(f'/api/{route}/start', json={**payload, 'grpo_reward_fn': '../unknown'})
    assert bad.status_code == 422
    if kind == 'llm':
        for incompatible in [dict(parallel_mode='multi_gpu'), dict(grpo_reward_rules=[{'type':'math'}])]:
            result = client.post('/api/training/notebook/llm', json={**payload, **incompatible})
            assert result.status_code == 400


def test_partial_rewards_preserve_magnitude_and_reject_invalid_values(monkeypatch):
    from backend.services.rewards.text import build_reward
    pytest.importorskip('homellm.training.rl.rewards.base')
    texts = ['BLUE red red', '', 'blue']
    refs = ['blue', 'blue', 'blue']
    vision = reward_function('token_f1')
    text = build_reward(dict(grpo_reward_fn='token_f1'))
    assert text.batch_call(texts, refs).tolist() == vision(texts, refs) == [0.5, 0., 1.]
    with pytest.raises(ValueError):
        reward_function('invalid')
    with pytest.raises(ValueError):
        registry.index([token_f1, token_f1])
    monkeypatch.setattr(token_f1, 'score', lambda *_: float('nan'))
    with pytest.raises(ValueError, match='nonfinite'):
        vision(['a'], ['a'])


def test_architecture_aliases_and_lazy_resolution(monkeypatch):
    from backend.services.models import registry as models
    calls = []
    monkeypatch.setattr(models, 'import_module', lambda name: calls.append(name))
    with pytest.raises(ValueError):
        models.model_classes('not.a.model')
    assert not calls
    for arch in models.ARCHITECTURES:
        assert models.REGISTRY[arch.id] is models.REGISTRY[arch.alias]
    with pytest.raises(ValueError):
        models.index(models.ARCHITECTURES * 2)


def test_simulation_and_catalog_registration():
    from backend.routes.environments import Connection
    from backend.services.environments.adapters import ADAPTERS, create
    from backend.services.environments.data_catalog import index_catalog
    from backend.services.benchmarking.catalog import validate_ids
    assert set(ADAPTERS) == set(get_args(Connection.model_fields['adapter'].annotation))
    with pytest.raises(ValueError, match='Unsupported'):
        create({'adapter': 'unknown'})
    with pytest.raises(ValueError, match='Duplicate'):
        validate_ids(['example', 'example'])
    with pytest.raises(ValueError, match='Duplicate'):
        index_catalog([dict(id='example'), dict(id='example')])
