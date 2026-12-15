"""Cross-studio transfer, with real JEPA updates and optional full notebook runs."""
import json
import os
from pathlib import Path
import pytest
import torch
from safetensors.torch import load_file

from backend.routes import jepa
from backend.services import vision_components as components
from backend.services.jepa.runtime import train
from backend.services.jepa.model import build
from backend.services.blueprint_analysis import analyze, synthetic_probe
from backend.services.vision_adapter import VisionAdapter

DEVICE = os.getenv('MAH_TRANSFER_DEVICE', 'cpu')
EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def blueprint():
    return json.loads((EXAMPLES / 'model-builder/looped-transformer.json').read_text())


@pytest.fixture
def ref(workspace, monkeypatch, client):
    monkeypatch.setenv('MODELS_AT_HOME_ROOT', str(workspace))
    monkeypatch.setattr(jepa, 'PROJECT_ROOT', workspace)
    target = workspace / '.jepa' / ('a' * 32)
    train(jepa.Recipe(steps=2, batch_size=2, device=DEVICE).settings(), build, target)
    (target / 'metrics.json').write_text('{"status":"completed"}')
    item, = client.get('/api/jepa/components').json()
    return item


def test_reject_incompatible_sources(ref, workspace):
    folder = workspace / '.jepa' / ref['id']
    cfg = dict(vision_component=ref, architecture='hf_vlm')
    with pytest.raises(ValueError, match='native'):
        components.validate_component(cfg)
    with pytest.raises(ValueError):
        components.VisionComponent(**{**ref, 'id':'../bad'})
    cfg['architecture'] = 'native_vla'
    with pytest.raises(ValueError, match='changed'):
        components.verified(dict(vision_component={**ref, 'sha256':'0'*64}))
    (folder / 'encoder.safetensors').write_bytes(b'broken')
    assert components.available(workspace) == []
    (folder / 'encoder.json').write_text('{"method":"vjepa", "frames":4}')
    assert components.available(workspace) == []
    with pytest.raises(ValueError, match='single-frame'):
        components.validate_component(cfg)


@pytest.mark.parametrize('task', ['vlm', 'vla'])
def test_lab_probe(ref, task):
    profile = dict(task=task, steps=1, seq_len=8, vision_component=ref)
    result = analyze(blueprint(), profile)
    assert result['trainable_parameters'] < result['parameters']
    probe = synthetic_probe(blueprint(), profile)
    assert probe['weight_update_norm'] > 0 and probe['image_sensitivity'] > 0


@pytest.mark.parametrize('frozen', [True, False])
def test_export_is_independent(ref, frozen, workspace):
    from backend.services.blueprint_multimodal import BlueprintVisionLM, normalize, save_vlm, load_vlm
    cfg = normalize(dict(model_blueprint_spec=blueprint(), vision_component={**ref,'frozen':frozen}), workspace, task='vlm')
    model = BlueprintVisionLM(cfg)
    components.initialize(model, cfg)
    adapter = model.core.patch_projection
    assert isinstance(adapter, VisionAdapter)
    weights = workspace / '.jepa' / ref['id'] / 'encoder.safetensors'
    original = load_file(weights)['patch.weight']
    assert torch.equal(original, adapter.encoder.patch.weight)
    images, ids = torch.rand(2, 3, 32, 32), torch.randint(3, 100, (2, 8))
    inputs = images, ids, torch.ones_like(ids)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    model(*inputs, labels=ids)['loss'].backward()
    assert adapter.projection.weight.grad.norm() > 0
    optimizer.step()
    assert torch.equal(original, adapter.encoder.patch.weight) == frozen
    save_vlm(workspace / 'saved', model, cfg)
    weights.unlink()
    restored = load_vlm(workspace / 'saved')
    torch.testing.assert_close(restored(*inputs)['logits'], model.eval()(*inputs)['logits'])


@pytest.mark.parametrize('architecture', ['rssm', 'latent_gru'])
def test_world(ref, workspace, architecture):
    from backend.tests.test_world_native import config
    from backend.services.world_training import train as fit
    c = config(workspace, architecture=architecture, vision_component=ref)
    from backend.services.world_model import WorldModel
    from backend.services.world_resources import native_parameters
    c['device'] = DEVICE
    assert native_parameters(c) == sum(p.numel() for p in WorldModel(c).parameters())
    report = fit(c, workspace / 'metrics.json')
    assert report['training_profile']['steps'] == c['max_steps']
    assert report['training_profile']['mean']['phases_ms']['gradients'] > 0
    saved = load_file(Path(c['output_dir']) / 'final_model/model.safetensors')
    original = load_file(workspace / '.jepa' / ref['id'] / 'encoder.safetensors')
    assert torch.equal(saved['encoder.0.encoder.patch.weight'], original['patch.weight'])


@pytest.mark.parametrize('architecture', ['blueprint_vlm', 'native_vla', 'blueprint_vla'])
def test_notebook(ref, architecture, client, workspace):
    kind = architecture[-3:]
    data = EXAMPLES / ('research-lab' if kind == 'vlm' else 'vla/robotics') / 'train.jsonl'
    settings = dict(architecture=architecture, stage=kind+'_sft', dataset_path=str(data), device=DEVICE,
                    mixed_precision='no', batch_size=2, max_steps=2, warmup_steps=0,
                    tuning_method='full', vision_component=ref)
    if architecture.startswith('blueprint'):
        settings.update(model_blueprint_spec=blueprint())
    if kind == 'vla':
        settings.update(offline_method='bc', action_horizon=8)
    response = client.post('/api/training/notebook/'+kind, json=settings)
    assert response.status_code == 200, response.text[:500]
    assert 'encoder.safetensors.b64' in response.text and ref['sha256'] in response.text
    if os.getenv('MAH_RUN_NOTEBOOKS') == '1':
        from scripts.smoke_pipeline_notebook import verify_notebook
        verify_notebook(client, workspace, kind, settings)


def test_paired_series_report(ref, workspace):
    from backend.routes.lab import SeriesRequest
    from backend.routes.vlm import _normalize_and_validate_vlm_config
    from backend.services.blueprint_vlm import train as fit
    from backend.services.lab import queue, series
    from homellm.training.vlm_common import MetricsLogger
    data = EXAMPLES / 'research-lab'
    payload = dict(architecture='blueprint_vlm', stage='vlm_sft', dataset_path=str(data/'train.jsonl'),
                   val_data_path=str(data/'validation.jsonl'), mixed_precision='no', batch_size=2,
                   gradient_accumulation=1, max_steps=2, warmup_steps=0, tuning_method='full',
                   model_blueprint_spec=blueprint(), vision_component=ref)
    req = SeriesRequest(kind='vlm', payload=payload, algorithms=['blueprint_vlm'], compare_vision=True,
                        learning_rates=[.001], seeds=[17], resource='cpu')
    with pytest.raises(ValueError, match='held-out'):
        series.plan(workspace, req.model_copy(update={'payload':dict(payload, val_data_path='')}))
    preview = series.plan(workspace, req)
    assert preview['jobs'] == 3
    result = series.plan(workspace, req.model_copy(update={'preview':False}))
    assert result['variants'] == preview['variants']
    state = queue.state(workspace)
    for row in state['entries']:
        config = dict(row['payload'])
        assert config['seed'] == 17
        _normalize_and_validate_vlm_config(config)
        directory = workspace / '.runs' / row['id']
        directory.mkdir()
        config['output_dir'] = str(directory / 'output')
        fit(config, MetricsLogger(directory / 'metrics.json'))
        row.update(run_id=row['id'], status='completed')
    queue.write(workspace, state)
    summary = series.report(workspace, result['series_id'])['summary']
    assert {s['algorithm'] for s in summary} == {'blueprint_vlm / '+mode for mode in ('scratch','frozen','finetune')}
    assert len(summary) == 6
    assert {s['metric'] for s in summary} == {'loss', 'step_ms'}
    assert all(s['mean'] > 0 for s in summary)
