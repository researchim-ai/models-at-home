"""Check the extension boundary across Studio and exported notebooks."""
from dataclasses import replace
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from backend.routes.policy import ObjectiveId
from backend.services.pipeline_notebook import sources
from backend.services.posttraining import REGISTRY, catalog, objective_module
from backend.services.posttraining.algorithms import MODULES
from backend.services.posttraining.registry import index_modules


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
@pytest.mark.parametrize('name', REGISTRY)
def test_advertised_algorithm_is_editable_in_both_notebooks(kind, stage, name):
    assert name in {item['id'] for item in catalog()}
    assert TypeAdapter(ObjectiveId).validate_python(name) == name
    files, visible = sources(kind, dict(stage=stage, grpo_algorithm=name, parallel_mode='single'))
    path = objective_module(name).replace('.', '/') + '.py'
    assert path in visible
    assert files[path] == (Path(__file__).resolve().parents[2] / path).read_text(encoding='utf-8')
    for module in MODULES:
        assert module.__name__.replace('.', '/') + '.py' in files


def test_registration_conflicts_and_alias():
    assert TypeAdapter(ObjectiveId).validate_python('drgrpo') == 'dr_grpo'
    with pytest.raises(ValueError, match='Duplicate'):
        index_modules([*MODULES, MODULES[0]])
    for invalid in [dict(id='drgrpo'), dict(id='../test'), dict(version=0),
                    dict(clip_high=float('nan')), dict(advantage=42)]:
        with pytest.raises(ValueError):
            replace(MODULES[0].POLICY, **invalid)


def test_discovery_does_not_initialize_training_frameworks():
    subprocess.run([sys.executable, '-c', """
import sys
from backend.services.posttraining import catalog
assert catalog()
assert not {'torch', 'transformers', 'unsloth'}.intersection(sys.modules)
"""], cwd=Path(__file__).resolve().parents[2], check=True)


@pytest.mark.parametrize('name', REGISTRY)
def test_policy_execution(name):
    """Run the actual native loss and a CPU backward pass on a masked group."""
    from types import SimpleNamespace
    import torch

    from backend.services.trainers.policy import native_config

    policy = REGISTRY[name]
    rl = native_config(dict(grpo_algorithm=name, grpo_group_size=4, grpo_max_new_tokens=8,
                            grpo_temperature=1., grpo_clip_eps_low=.2, grpo_clip_eps_high=policy.clip_high,
                            grpo_kl_weight=policy.text_kl))
    scores = torch.tensor([0., 1., 1., 3.], requires_grad=True)
    advantage = policy.advantages(scores, rl)
    assert not advantage.requires_grad
    torch.testing.assert_close(scores.detach(), torch.tensor([0., 1., 1., 3.]))
    logps = torch.full((4, 3), -1., requires_grad=True)
    mask = torch.ones_like(logps)
    mask[0, -1] = 0
    batch = SimpleNamespace(action_log_probs=logps.detach(), advantages=advantage[:, None],
                            action_mask=mask, log_probs_ref=logps.detach())
    kwargs = {}
    if policy.base == 'sdpo':
        kwargs.update(teacher_log_probs=logps.detach() + .1, distillation_mask=torch.ones(4))
    loss, metrics = policy.loss(None, rl)(logps, batch, **kwargs)
    assert loss.ndim == 0 and torch.isfinite(loss) and hasattr(metrics, 'get')
    loss.backward()
    assert torch.isfinite(logps.grad).all() and logps.grad.abs().sum() > 0
    assert logps.grad[0, -1] == 0
