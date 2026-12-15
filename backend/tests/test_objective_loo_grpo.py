import pytest
import torch

from backend.services.posttraining import objective


def test_loo_centering_is_independent_for_each_prompt():
    policy = objective('loo_grpo')
    scores = torch.tensor([[0.0, 1.0, 2.0], [3.0, 3.0, 3.0]])
    result = policy.advantages(scores, None)
    torch.testing.assert_close(result, torch.tensor([[-1.5, 0.0, 1.5], [0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match='two responses'):
        policy.advantages(scores[:, :1], None)
