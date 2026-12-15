"""Numerical, scheduling and portable export contracts for post-training NGU."""
from types import SimpleNamespace

import nbformat
import pytest
import torch

from backend.routes.policy import NGUSettings
from backend.services.posttraining import objective
from backend.services.posttraining.algorithms.ngu import anchored_advantages, collect_batch
from backend.services.trainers.update import PolicyUpdate


def test_anchor_preserves_positive_signal_and_zero_sum():
    good = torch.tensor([False, True, True, False, False])
    values = anchored_advantages(good, 8)
    torch.testing.assert_close(values, torch.tensor([-.5, .75, .75, -.5, -.5]))
    assert values.sum() == 0
    policy = objective('ngu')
    assert policy.native_only and policy.paper == '2609.13443'
    scores = torch.tensor([.1, .2, .5, .7])
    torch.testing.assert_close(policy.advantages(scores, SimpleNamespace(ngu_threshold=.7)),
                               torch.tensor([-.25, -.25, -.25, .75]))


def test_batched_objective_does_not_mix_prompts():
    scores = torch.tensor([[0., 1.], [1., 1.], [0., 0.]])
    actual = objective('ngu').advantages(scores, SimpleNamespace())
    torch.testing.assert_close(actual, torch.tensor([[-.5, .5], [0., 0.], [0., 0.]]))
    assert not anchored_advantages(torch.tensor([True, True]), 8).any()


class Probe(PolicyUpdate):
    def __init__(self, outcomes, **config):
        from homellm.training.rl.experience import ReplayBuffer
        self.torch = torch
        self.data = [0, 1, 2]
        self.order = self.data
        self.rl = SimpleNamespace(group_size=2, max_new_tokens=8, max_refill_rounds=0,
                                  algorithm=SimpleNamespace(value='grpo'))
        self.config = dict(stage='grpo', grpo_algorithm='ngu', grpo_max_prompts=3,
                           **NGUSettings(ngu_continue_prob=1).model_dump())
        self.config.update(config)
        self.step = self.cursor = self.generated = self.filtered = 0
        self.metrics = SimpleNamespace(metrics={}, update=lambda **kw: None, log_sample_output=lambda *a: None)
        self.buffer = ReplayBuffer()
        self.sidecars = {}
        self.outcomes = iter(outcomes)
        self.calls = []

    def _score_group(self, inputs, completions, texts, scores, advantages, uid):
        return [SimpleNamespace(returns=x.view(1), behavior_step=self.step) for x in scores]

    def _collect(self):
        index = self._next_index(self.order)
        self.calls.append((index, self._generation_limit()))
        self._record_group({'input_ids': torch.tensor([[index]])}, [[1], [1]], ['x', 'y'],
                           torch.tensor(next(self.outcomes), dtype=torch.float),
                           index=index, prompt=[{'content': str(index)}])


@pytest.mark.parametrize('age,expected', [(1, [-.75, .75]), (4, [-.25, -.25, -.25, .75])])
def test_retry_crosses_update_preserves_count_and_behavior(tmp_path, age, expected):
    trainer = Probe([[0, 0], [1, 0], [0, 1]], ngu_max_age=age, ngu_token_budget=12)
    collect_batch(trainer, 1)
    assert trainer.calls == [(0, 6), (1, 6)]
    path = tmp_path / 'queue.pt'
    torch.save(trainer.ngu_queue, path)
    trainer.ngu_queue = torch.load(path, weights_only=False)
    trainer.step += 1
    collect_batch(trainer, 1)
    assert trainer.calls[-1] == (0, 5) and trainer.cursor == 2
    assert trainer.ngu_queue.recovered == 1
    assert trainer.ngu_queue.expired == (2 if age == 1 else 0)
    assert [i.advantages.item() for i in trainer.buffer.items] == expected
    assert trainer.buffer.items[0].behavior_step == (1 if age == 1 else 0)
    assert len({i.prompt_id for i in trainer.buffer.items}) == 1


@pytest.mark.parametrize('setting,metric', [
    ({'ngu_continue_prob': 0}, 'abandoned'),
    ({'ngu_max_rounds': 1}, 'exhausted'),
    ({'ngu_token_budget': 3}, 'exhausted'),
])
def test_limits_never_update_on_failed_groups(setting, metric):
    trainer = Probe([[0, 0], [1, 1], [0, 1]], **setting)
    trainer.rl.max_refill_rounds = 2  # Allow two replacements even when max_rounds=1.
    collect_batch(trainer, 1)
    assert getattr(trainer.ngu_queue, metric) == trainer.ngu_queue.uniform == 1
    assert trainer.ngu_queue.retries == 0 and trainer.filtered == 2
    assert len(trainer.buffer.items) == 2


def test_prompt_limit_allows_outstanding_attempt_and_uniform_success():
    trainer = Probe([[0, 0], [1, 1]], grpo_max_prompts=1)
    collect_batch(trainer, 1)
    assert trainer.cursor == 1 and trainer.ngu_queue.retries == 1
    assert [x.advantages.item() for x in trainer.buffer.items] == [-.5, -.5, .5, .5]


def test_no_mixed_groups_fails_without_optimizer_step():
    trainer = Probe([[0, 0]], stage='vlm_grpo', ngu_max_rounds=1)
    with pytest.raises(ValueError, match='no mixed'):
        collect_batch(trainer, 1)
    assert not trainer.buffer.items and trainer.step == 0


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
def test_ngu_notebook_and_budget_validation(client, workspace, kind, stage):
    data = workspace / 'task.jsonl'
    data.write_text('{}')
    model = workspace / 'model'
    model.mkdir()
    raw = dict(stage=stage, model_path=str(model), dataset_path=str(data), grpo_algorithm='ngu',
               grpo_group_size=4, ngu_max_rounds=6, ngu_max_age=3, ngu_continue_prob=.8)
    endpoint = f'/api/training/notebook/{kind}'
    response = client.post(endpoint, json=raw)
    assert response.status_code == 200, response.text[:300]
    nb = response.json()
    nbformat.validate(nb)
    assert nb['metadata']['studio']['objective'] == 'ngu'
    code = '\n'.join(c['source'] for c in nb['cells'] if c['cell_type'] == 'code')
    assert 'class RetryQueue' in code and 'def anchored_advantages' in code
    assert "'ngu_continue_prob': 0.8" in code and '2609.13443' in code
    for patch in [{'ngu_max_age': 0}, {'ngu_continue_prob': 1.1}, {'ngu_token_budget': 3}]:
        assert client.post(endpoint, json={**raw, **patch}).status_code in (400, 422)
