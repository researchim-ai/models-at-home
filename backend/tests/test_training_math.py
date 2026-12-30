"""Numerical contracts for shared native training paths."""

from types import SimpleNamespace

import pytest
import torch

from backend.services.posttraining import REGISTRY
from backend.services.trainers.policy import (
    native_config,
    selected_log_probs,
    split_completions,
)
from backend.services.trainers.update import PolicyUpdate, reduction_weights
from backend.services.vla_training import action_loss, update_weights


def config(name):
    return native_config(
        {
            'grpo_algorithm': name,
            'grpo_group_size': 2,
            'grpo_max_new_tokens': 8,
            'grpo_temperature': 1.0,
            'grpo_clip_eps_low': 0.2,
            'grpo_clip_eps_high': 0.28,
            'grpo_kl_weight': 0.04,
        }
    )


@pytest.mark.parametrize('name', ['grpo', 'dr_grpo', 'dapo', 'rank_grpo', 'sdpo'])
def test_accumulated_policy_matches_padded_batch(name):
    rl = config(name)
    objective = REGISTRY[name]
    fn = objective.loss(None, rl)
    scores = torch.tensor([0.1, 1.0])
    advantage = objective.advantages(scores, rl)[:, None]
    x = torch.tensor([[-2.0, -3.0, -4.0], [-1.0, -2.0, -3.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    old = x.detach() - 0.02
    ref = x.detach() + 0.03
    teacher = x.detach() + 0.2

    def compute(rows, compact):
        batch = SimpleNamespace(
            action_log_probs=old[rows],
            log_probs_ref=ref[rows],
            action_mask=mask[rows],
            advantages=advantage[rows],
        )
        options = {'teacher_log_probs': teacher[rows]} if name == 'sdpo' else {}
        return fn(x[rows], batch, compact_metrics=compact, **options)

    whole, _ = compute(slice(None), False)
    expected = torch.autograd.grad(whole, x)[0]
    items = [SimpleNamespace(action_mask=row) for row in mask]
    weights = reduction_weights(items, rl.token_level_loss)
    assert weights == ([0.25, 0.75] if name == 'dapo' else [0.5, 0.5])
    total = 0.0
    for i, weight in enumerate(weights):
        rows = slice(i, i + 1)
        loss, stats = compute(rows, True)
        full, metrics = compute(rows, False)
        torch.testing.assert_close(full, loss)
        assert torch.isfinite(torch.tensor(metrics['advantages_std']))
        assert float(stats['kl_mean']) == pytest.approx(metrics['kl_mean'])
        total = total + weight * loss
    torch.testing.assert_close(total, whole)
    torch.testing.assert_close(torch.autograd.grad(total, x)[0], expected)
    assert not expected[0, 1:].any()


def test_vla_short_microbatch_does_not_overweight_terminal_actions():
    config = {'action_type': 'continuous'}
    pred = torch.tensor([[[0.1], [0.2], [0.3]], [[0.4], [0.5], [0.6]]], requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    target = torch.zeros_like(pred)
    groups = [[{'actions': [0]}], [{'actions': [0, 0, 0]}]]
    assert update_weights(groups, external=True) == [0.5, 0.5]
    weights = update_weights(groups, external=False)
    assert weights == [0.25, 0.75]
    full = action_loss(pred, target, mask, config)
    accumulated = sum(
        w * action_loss(pred[i : i + 1], target[i : i + 1], mask[i : i + 1], config)
        for i, w in enumerate(weights)
    )
    torch.testing.assert_close(accumulated, full)
    torch.testing.assert_close(
        torch.autograd.grad(accumulated, pred)[0], torch.autograd.grad(full, pred)[0]
    )


def test_completion_alignment_and_limited_logits():
    class Head(torch.nn.Module):
        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            assert logits_to_keep == 3
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    ids = torch.tensor([[4, 3, 1, 2, 2], [4, 3, 3, 1, 0]])
    assert [r.tolist() for r in split_completions(ids, 2, [0, 2])] == [[1, 2], [3, 1, 0]]
    logits = torch.randn(2, 5, 6, requires_grad=True)
    expected = logits.log_softmax(-1)[:, 2:4].gather(-1, ids[:, 3:, None]).squeeze(-1)
    actual = selected_log_probs(Head(), {'input_ids': ids}, 2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), logits)[0], torch.autograd.grad(expected.sum(), logits)[0]
    )
    with pytest.raises(ValueError):
        selected_log_probs(Head(), {'input_ids': ids}, 0)


@pytest.mark.parametrize('name', ['dapo', 'sdpo'])
def test_constant_groups_skip_all_scoring_forwards(name):
    trainer = PolicyUpdate()
    trainer.torch = torch
    trainer.rl = config(name)
    trainer.generated = trainer.filtered = 0
    trainer.metrics = SimpleNamespace(log_sample_output=lambda *args: None)
    trainer.successful = {}
    trainer._score_group = lambda *args: pytest.fail('Unnecessary model forward')
    added, _ = trainer._record_group(
        {}, [torch.tensor([1])] * 2, ['a', 'b'], torch.ones(2), index=3, prompt=[{'content': 'question'}]
    )
    assert not added and trainer.generated == trainer.filtered == 1
    if name == 'sdpo':
        assert trainer.successful[3] == 'a'


def test_small_kl_and_penalty_edges():
    from homellm.training.rl.loss import approx_kl_divergence, compute_overlong_penalty

    delta = torch.tensor([1e-4, -1e-4, 0.0])
    kl = approx_kl_divergence(torch.zeros_like(delta), delta)
    torch.testing.assert_close(
        kl.double(), delta.double().expm1() - delta.double(), rtol=0.002, atol=1e-12
    )
    lengths = torch.tensor([2, 4, 5, 6, 7])
    assert compute_overlong_penalty(lengths, 6, 2).tolist() == [0, 0, -0.5, -1, -1]
    assert compute_overlong_penalty(lengths, 6, 0).tolist() == [0, 0, 0, 0, -1]


def test_grpo_clipping_and_gradient_against_hand_calculation():
    from homellm.training.rl.loss import GRPOLoss

    old = torch.full((5, 1), -3.0)
    ratios = torch.tensor([[2.0], [0.5], [5.0], [1.0], [1.1]])
    x = (old + ratios.log()).requires_grad_()
    batch = SimpleNamespace(
        action_log_probs=old,
        log_probs_ref=None,
        action_mask=torch.ones_like(x),
        advantages=torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [-1.0]]),
    )
    loss, _ = GRPOLoss(clip_eps_low=0.2, clip_eps_high=0.28)(x, batch)
    # Upper clip, lower clip, dual clip, then two unsaturated tokens.
    assert loss.item() == pytest.approx((-1.28 + 0.8 + 3 - 1 + 1.1) / 5)
    loss.backward()
    torch.testing.assert_close(x.grad.flatten(), torch.tensor([0.0, 0.0, 0.0, -1.0, 1.1]) / 5)


def test_hybrid_normalization_preserves_padding_classes_and_input():
    import numpy as np

    from backend.services.vla_data import normalized_targets

    actions = np.array([[5, 1], [1, 0]], dtype=np.float32)
    rows = [{'state': np.array([3.0]), 'actions': actions[:n]} for n in (1, 2)]
    settings = {'action_dim': 1, 'action_horizon': 2, 'action_type': 'hybrid', 'discrete_classes': [2]}
    stats = {'state': {'mean': [1], 'std': [2]}, 'action': {'mean': [3], 'std': [2]}}
    states, targets, mask = normalized_targets(rows, settings, stats)
    assert states.tolist() == [[1], [1]]
    assert targets.tolist() == [[[1, 1], [0, 0]], [[1, 1], [-1, 0]]]
    assert mask.tolist() == [[True, False], [True, True]]
    assert actions.tolist() == [[5, 1], [1, 0]]


def test_group_scoring_preserves_order_images_and_gradients():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(10, 10)
            self.calls = []

        def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, use_cache):
            size = len(input_ids)
            assert attention_mask.shape == input_ids.shape
            assert pixel_values.tolist() == [[4], [5], [6]] * size
            assert image_grid_thw.tolist() == [[1, 1, 2], [1, 1, 1]] * size
            self.calls.append(size)
            return SimpleNamespace(logits=self.table(input_ids))

    from backend.services.trainers.policy import scoring_inputs

    t = PolicyUpdate()
    t.config = {'mixed_precision': 'no'}
    t.rl = SimpleNamespace(kl_weight=0.1)
    t.torch = torch
    t.model, t.reference = Model(), Model()
    inputs = {
        'input_ids': torch.tensor([[2, 1]]),
        'pixel_values': torch.tensor([[4], [5], [6]]),
        'image_grid_thw': torch.tensor([[1, 1, 2], [1, 1, 1]]),
    }
    actions = [torch.tensor(row) for row in ([1, 3], [4], [6, 8], [5])]
    args = (inputs, actions, list('abcd'), torch.arange(4), torch.arange(4), 7)
    with torch.no_grad():
        serial = t._score_group(*args)
        t.config['grpo_scoring_batch_size'] = 4
        packed = t._score_group(*args)
    assert t.model.calls == t.reference.calls == [1, 1, 1, 1, 2, 2]
    for a, b in zip(serial, packed, strict=True):
        assert a.completion_text == b.completion_text
        for key in ('sequences', 'returns', 'advantages', 'action_log_probs', 'log_probs_ref'):
            torch.testing.assert_close(getattr(a, key), getattr(b, key))

    def grad(groups):
        total = sum(t._log_probs(t.model, scoring_inputs(inputs, group), 2).sum() for group in groups)
        return torch.autograd.grad(total, t.model.table.weight)[0]

    torch.testing.assert_close(grad([actions[::2]]), grad([[actions[0]], [actions[2]]]))


def test_scoring_retries_only_oom_and_remembers_smaller_batches():
    from backend.services.trainers.policy import scoring_batches

    trainer = PolicyUpdate()
    trainer.config = {'grpo_scoring_batch_size': 4}
    trainer.torch = torch
    sizes = []

    def score(inputs, actions):
        sizes.append(len(actions))
        if len(actions) > 2:
            raise torch.cuda.OutOfMemoryError()
        return torch.ones(len(actions), 2), torch.stack(actions), None

    trainer._score_batch = score
    actions = list(torch.arange(8).view(8, 1))
    inputs = {'input_ids': torch.tensor([[2]])}
    args = (inputs, actions, list('abcdefgh'), torch.arange(8), torch.arange(8), 3)
    trainer.config['policy_deterministic'] = True
    trainer._restore_scoring({'scoring_limit': 2})
    with pytest.raises(torch.cuda.OutOfMemoryError):
        trainer._score_group(*args)
    assert sizes == [4] and trainer.scoring_limit == 4
    sizes.clear()
    trainer.config['policy_deterministic'] = False
    items = trainer._score_group(*args)
    assert [item.action_log_probs.item() for item in items] == list(range(8))
    assert sizes == [4, 2, 2, 2, 2] and trainer.scoring_limit == 2
    inputs['custom_layout'] = torch.ones(3)
    assert list(scoring_batches(inputs, actions, 4)) == [[i] for i in range(8)]

    def fail(*args):
        raise torch.cuda.OutOfMemoryError()

    trainer._score_batch = fail
    with pytest.raises(torch.cuda.OutOfMemoryError):
        trainer._score_group(*args)


@pytest.mark.parametrize('stage,settings,expected', [
    ('vlm_grpo',dict(policy_auto_scoring=True),'1'),
    ('vlm_grpo',dict(grpo_scoring_batch_size=2),'1'),
    ('vlm_grpo',dict(grpo_scoring_batch_size=1),None),
    ('vlm_sft',dict(policy_auto_scoring=True),None),
    ('grpo',dict(policy_auto_scoring=True),None),
])
def test_unsloth_scoring_compilation_is_selected_before_import(monkeypatch,stage,settings,expected):
    from backend.services.accelerators import runtime

    env = {}
    seen = []
    monkeypatch.setattr(runtime, 'os', SimpleNamespace(environ=env))
    monkeypatch.setattr(runtime, 'import_module', lambda name: seen.append((name, env.get('UNSLOTH_COMPILE_DISABLE'))))
    runtime.prepare_worker(dict(stage=stage, training_backend='unsloth', **settings))
    assert seen == [('unsloth', expected)]
    env['UNSLOTH_COMPILE_DISABLE'] = '0'
    runtime.prepare_worker(dict(stage=stage, training_backend='unsloth', **settings))
    assert seen[-1] == ('unsloth', '0')
