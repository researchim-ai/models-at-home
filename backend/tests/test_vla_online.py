import pytest
import torch
from backend.routes.vla import VLATrainingRequest, normalized
from backend.services.vla_online import demonstrations, probe
from backend.services.vla_training import train
from homellm.training.vlm_common import MetricsLogger
from safetensors.torch import load_file


def test_online_resume_and_notebook(tmp_path, client):
    demo = demonstrations(tmp_path, 'grid', 42)
    settings = dict(
        **demo,
        mixed_precision='no',
        device='cpu',
        max_steps=4,
        online_after=1,
        online_horizon=5,
        online_group=3,
        online_eval=2,
        eval_every=2,
        save_every=2,
    )
    data = client.post('/api/training/notebook/vla', json=settings)
    assert data.status_code == 200, data.text[:200]
    assert data.json()['metadata']['studio']['objective']=='grpo'
    files = data.json()['metadata']['studio']['sha256']
    assert {
        'backend/services/vla_online.py',
        'backend/services/environments/simulation/grid.py',
        'models-at-home/homellm/training/rl/loss.py',
    } <= set(files)
    runs = []
    for run in ['full', 'resume']:
        directory = tmp_path / run
        directory.mkdir()
        cfg = normalized(VLATrainingRequest(**settings, output_dir=str(directory)))
        if run == 'resume':
            cfg['resume_from_checkpoint'] = str(tmp_path / 'full' / 'checkpoint-2')
        assert probe(cfg)
        logger = MetricsLogger(directory / 'metrics.json')
        train(cfg, logger)
        m = logger.metrics
        assert [x['step'] for x in m['online_evaluation']] == [1, 2, 4]
        assert m['action_phase'] == 'grpo'
        assert len(m['online_group_report']['scores']) == 3
        assert any(n > 0 for n in m['grad_norm_history'][-2:])
        runs.append(load_file(directory / 'final_model' / 'policy.safetensors'))
    for k in runs[0]:
        assert torch.equal(runs[0][k], runs[1][k])


def test_simulator_contract(tmp_path):
    demo = demonstrations(tmp_path, 'grid', 42)
    for extra in [
        dict(online_horizon=0),
        dict(online_group=1),
        dict(action_dim=3),
        dict(mixed_precision='bf16'),
        dict(online_after=10, max_steps=10),
        dict(offline_method='iql'),
    ]:
        with pytest.raises(ValueError):
            VLATrainingRequest(**{**demo, 'mixed_precision': 'no', **extra})
