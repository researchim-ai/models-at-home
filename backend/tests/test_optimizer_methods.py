from copy import deepcopy

import pytest
import torch
from torch import nn
from pydantic import ValidationError

from backend.routes.training import TrainingRequest
from backend.routes.vlm import VLMTrainingRequest
from backend.services.optimizer_methods import comparison, measure, normalize
from homellm.training.factored import create_optimizer
from homellm.training.optimizers import MuonWithAuxAdam


def make(model, name='galore', rank=3):
    return create_optimizer(model, dict(optimizer=name, galore_rank=rank, galore_gap=2),
                            lr=.01, weight_decay=.1, betas=(.9, .95), eps=1e-8)


@pytest.mark.parametrize('shape', [(16, 8), (8, 16), (12, 12)])
def test_galore_projection_and_dense_reference(shape):
    torch.manual_seed(10)
    model = nn.Linear(*shape)
    opt = make(model)
    w, b = model.weight, model.bias
    w.grad, b.grad = torch.randn_like(w), torch.randn_like(b)
    ref = nn.Parameter(b.detach().clone())
    ref.grad = b.grad.clone()
    torch.optim.AdamW([ref], lr=.01, weight_decay=.1, betas=(.9, .95)).step()
    old = w.detach().clone()
    opt.step()
    torch.testing.assert_close(b, ref)
    basis = opt.state[w]['basis']
    assert basis.untyped_storage().nbytes() == 3 * min(shape) * 4
    right = w.size(0) >= w.size(1)
    g = w.grad @ basis.T if right else basis.T @ w.grad
    step = g / (g.abs() + 1e-8)
    torch.testing.assert_close(w, old * .999 - .01 * (step @ basis if right else basis @ step))
    assert measure(opt, w.device)['optimizer_state_mib'] * 2**20 < 8 * (w.numel() + b.numel())
    opt.step()
    assert opt.state[w]['basis'] is basis
    opt.step()
    assert opt.state[w]['basis'] is not basis


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_galore_exact_resume(dtype):
    torch.manual_seed(42)
    model = nn.Linear(14, 24, dtype=dtype)
    opt = make(model)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    clone = deepcopy(model)
    resumed = make(clone)
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    for _ in range(3):
        for p, q in zip(model.parameters(), clone.parameters()):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        resumed.step()
        for p, q in zip(model.parameters(), clone.parameters()):
            assert torch.equal(p, q)


def test_tied_head_and_rank_guard():
    model = nn.Module()
    model.embed = nn.Embedding(64, 16)
    model.lm_head = nn.Linear(16, 64)
    model.lm_head.weight = model.embed.weight
    model.layer = nn.Linear(16, 16)
    model.frozen = nn.Linear(16, 16).requires_grad_(False)
    assert make(model).param_groups[0]['params'] == [model.layer.weight]
    with pytest.raises(ValueError, match='Reduce'):
        make(model, rank=16)


def test_adafactor_external_schedule_and_muon_scale():
    model = nn.Linear(16, 32)
    opt = make(model, 'adafactor')
    model.weight.grad = torch.randn_like(model.weight)
    opt.step()
    assert opt.param_groups[0]['lr'] == .01
    assert opt.state[model.weight]['exp_avg_sq_row'].shape == (32,)
    assert opt.state[model.weight]['exp_avg_sq_col'].shape == (16,)
    muon = MuonWithAuxAdam(model.parameters(), named_params=list(model.named_parameters(prefix='layers.0')),
                           muon_adjust_lr_fn='match_rms_adamw')
    muon.param_groups[0]['lr'] = .003
    saved = muon.state_dict()
    muon.param_groups[0]['lr'] = .01
    muon.load_state_dict(saved)
    assert muon.param_groups[0]['lr'] == .003
    assert muon._update_scale(model.weight) == pytest.approx(.2 * 32**.5)


@pytest.mark.parametrize('config', [
    dict(optimizer='galore', use_lora=True), dict(optimizer='muon', tuning_method='qlora'),
    dict(optimizer='adafactor', stage='vlm_grpo'), dict(optimizer='galore', training_backend='unsloth'),
    dict(optimizer='adafactor', parallel_mode='fsdp'), dict(optimizer='adafactor', peft_variant='loraplus'),
])
def test_unsupported(config):
    with pytest.raises(ValueError):
        normalize(config)


def test_catalog_and_comparison(client):
    rows = client.get('/api/training/optimizers').json()
    assert {r['id'] for r in rows} == {'galore', 'adafactor', 'muon'}
    assert all(r['ru']['diagnostic'] and r['en']['use'] for r in rows)
    for cls in (TrainingRequest, VLMTrainingRequest):
        with pytest.raises(ValidationError):
            cls(optimizer='galore', galore_gap=0)
        cfg = cls(optimizer='galore', tuning_method='full', use_lora=False).model_dump()
        normalize(cfg)
        stats = dict(optimizer_state_mib=1)
        key = comparison(cfg, stats)['group']
        assert comparison(dict(cfg, optimizer='adamw', run_id='other'), stats)['group'] == key
        assert comparison(dict(cfg, batch_size=50), stats)['group'] != key
        assert comparison(dict(cfg, resume_from_checkpoint='checkpoint'), stats) is None
