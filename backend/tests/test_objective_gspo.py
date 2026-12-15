from types import SimpleNamespace

import pytest
import torch

from backend.routes.training import TrainingRequest
from backend.routes.vlm import VLMTrainingRequest
from backend.services.posttraining import objective
from backend.services.trainers.policy import native_config


@pytest.mark.parametrize('schema', [TrainingRequest, VLMTrainingRequest])
def test_gspo_bounds_and_explicit_overrides(schema):
    request = schema(grpo_algorithm='gspo')
    assert (request.grpo_clip_eps_low, request.grpo_clip_eps_high) == (0.0003, 0.0004)
    assert request.grpo_kl_weight == 0
    custom = schema(grpo_algorithm='gspo', grpo_clip_eps_high=0.01, grpo_kl_weight=0.04)
    assert custom.grpo_clip_eps_high == 0.01 and custom.grpo_kl_weight == 0.04


def test_gspo_clips_sequence_after_geometric_mean():
    rl = native_config(TrainingRequest(grpo_algorithm='gspo').model_dump())
    old = torch.full((3, 3), -4.0)
    ratios = torch.tensor([[2.0, 0.5, 9.0], [1.01, 1.01, 1.0], [0.98, 0.98, 1.0]])
    current = (old + ratios.log()).requires_grad_()
    batch = SimpleNamespace(
        action_log_probs=old,
        advantages=torch.tensor([[1.0], [1.0], [-1.0]]),
        action_mask=torch.tensor([[1, 1, 0]] * 3),
    )
    loss, _ = objective('gspo').loss(None, rl)(current, batch)
    assert loss.item() == pytest.approx((-1 - 1.0004 + 0.9997) / 3)
    loss.backward()
    expected = torch.zeros_like(current)
    expected[0, :2] = -1 / 6
    torch.testing.assert_close(current.grad, expected)
