import math
from types import SimpleNamespace

import pytest
import torch

from backend.routes.training import TrainingRequest
from backend.services.posttraining import objective
from backend.services.trainers.policy import native_config


@pytest.mark.parametrize(('advantage', 'tau'), [(1.0, 1.0), (-1.0, 1.05)])
def test_sapo_gate_and_derivative(advantage, tau):
    rl = native_config(TrainingRequest(grpo_algorithm='sapo').model_dump())
    old = torch.full((1, 3), -3.0)
    current = (old + torch.tensor([[0.0, math.log(2), 0.2]])).requires_grad_()
    batch = SimpleNamespace(
        action_log_probs=old, advantages=torch.tensor([advantage]), action_mask=torch.tensor([[1, 1, 0]])
    )
    loss, _ = objective('sapo').loss(None, rl)(current, batch)
    p = 1 / (1 + math.exp(-tau))
    assert loss.item() == pytest.approx(-advantage * (0.5 + p) * 2 / tau)
    loss.backward()
    expected = -advantage * torch.tensor([[0.5, 4 * p * (1 - p), 0.0]])
    torch.testing.assert_close(current.grad, expected)


@pytest.mark.parametrize('name', ['sapo', 'gspo'])
def test_response_loss_masks_reference_kl_and_preserves_gradients(name):
    rl = native_config(TrainingRequest(grpo_algorithm=name, grpo_kl_weight=0.1).model_dump())
    x = torch.full((2, 2), -4.0, requires_grad=True)
    ref = x.detach() + torch.tensor([[0.2, 1.0], [0.3, 0.3]])
    batch = SimpleNamespace(
        action_log_probs=x.detach(),
        advantages=torch.zeros(2, 1),
        action_mask=torch.tensor([[1, 0], [1, 1]]),
        log_probs_ref=ref,
    )
    loss, metrics = objective(name).loss(None, rl)(x, batch)
    expected = sum(math.expm1(d) - d for d in (0.2, 0.3)) / 2
    assert loss.item() == pytest.approx(0.1 * expected)
    assert metrics['kl_mean'].item() == pytest.approx(expected)
    loss.backward()
    assert x.grad[0, 1] == 0 and x.grad[1, 0] < 0
