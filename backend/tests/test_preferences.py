"""Numerical contracts, data safety and exported training code for preference objectives."""

import json
import math
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from backend.services.datasets.text import load_records
from backend.services.posttraining import objective
from backend.services.posttraining.preferences import answer_tokens
from backend.services.trainers.update import PolicyUpdate
from backend.services.vlm_runtime import training_record


def softplus(x):
    return math.log1p(math.exp(x))


@pytest.mark.parametrize(
    'name, expected',
    [
        ('dpo', softplus(-0.15)),
        ('online_dpo', softplus(-0.15)),
        ('ipo', (1 - 5) ** 2),
        ('simpo', softplus(1 - 2 * 1.5)),
        ('orpo', 0.5 + 0.1 * softplus(math.log(math.expm1(0.5) / math.expm1(2)))),
        ('seq_kd', 1.25),
    ],
)
def test_preference_gradient(name, expected):
    policy = objective(name)
    current = torch.tensor([[-0.5, -12.0], [-1.0, -3.0]], requires_grad=True)
    reference = torch.tensor([[-1.0, -20.0], [-1.5, -1.5]], requires_grad=True)
    batch = SimpleNamespace(
        action_mask=torch.tensor([[1, 0], [1, 1]]),
        log_probs_ref=reference if policy.needs_reference else None,
    )
    loss, stats = policy.loss(None, None)(current, batch)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert reference.grad is None
    assert current.grad[0, 0] < 0 and current.grad[0, 1] == 0
    if name == 'seq_kd':
        assert not stats and current.grad[1, 0] < 0
    else:
        assert stats['preference_accuracy'] == 1 and current.grad[1, 0] > 0


def test_preference_rows(tmp_path):
    record = {'prompt': 'Color?', 'chosen': 'red', 'rejected': 'blue'}
    path = tmp_path / 'examples.jsonl'
    path.write_text(json.dumps(record))
    row = load_records(path, 'pairs')[0]
    assert row['messages'] == [{'role': 'user', 'content': 'Color?'}]
    assert row['targets'] == ['red', 'blue']
    vlm, targets = training_record(
        {**record, 'image': 'sample.png'}, {'stage': 'vlm_grpo', 'grpo_algorithm': 'ipo'}
    )
    assert vlm['answer'] == 'red' and vlm['image'] == 'sample.png' and targets == row['targets']
    for rejected in ('', None, ' red '):
        path.write_text(json.dumps({**record, 'rejected': rejected}))
        with pytest.raises(ValueError, match='line 1'):
            load_records(path, 'pairs')


def test_collapsed_tokens_and_eos():
    class Tokenizer:
        eos_token_id = 9

        def __call__(self, texts, add_special_tokens):
            return {'input_ids': [list(map(int, text)) for text in texts]}

    assert answer_tokens(Tokenizer(), ['19', '2']) == [[1, 9], [2, 9]]
    with pytest.raises(ValueError, match='identical'):
        answer_tokens(Tokenizer(), ['19', '1'])


def test_online_dpo_ties_are_skipped_and_extremes_keep_order():
    trainer = PolicyUpdate()
    trainer.torch = torch
    trainer.pairs = []
    trainer.rl = SimpleNamespace(algorithm=SimpleNamespace(value='grpo'))
    trainer.objective = objective('online_dpo')
    trainer.metrics = SimpleNamespace(log_sample_output=lambda *args: None)
    trainer.generated = trainer.filtered = 0
    rows = torch.tensor([[1], [2], [3]])
    for scores in ([1.0, 1.0, 1.0], [0.0, -1.0, 1.0]):
        trainer._record_group(
            {}, rows, ['a', 'b', 'c'], torch.tensor(scores), index=0, prompt=[{'content': 'p'}]
        )
    assert trainer.filtered == 1 and len(trainer.pairs) == 1
    assert [row.item() for row in trainer.pairs[0][1]] == [3, 2]


def test_frozen_text_cache_excludes_online_and_images():
    trainer = PolicyUpdate()
    trainer.config = {'stage': 'grpo'}
    trainer.model = SimpleNamespace(device='cpu')
    trainer.reference_cache = OrderedDict()
    calls = []

    def reference(inputs, width):
        calls.append(width)
        return torch.zeros(2, width)

    trainer._reference_log_probs = reference
    for key in (0, 0, None, None):
        trainer._pair_reference(key, {}, 2)
    trainer.config['stage'] = 'vlm_grpo'
    trainer._pair_reference(0, {}, 2)
    assert calls == [2] * 4


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
@pytest.mark.parametrize('name', ['dpo', 'online_dpo', 'ipo', 'simpo', 'orpo', 'seq_kd'])
def test_preference_notebook(client, workspace, kind, stage, name):
    path = workspace / 'data.jsonl'
    path.write_text('{}')
    response = client.post(
        f'/api/training/notebook/{kind}',
        json={
            'model_path': 'base',
            'dataset_path': str(path),
            'stage': stage,
            'grpo_algorithm': name,
            'preference_beta': 0.3,
        },
    )
    assert response.status_code == 200, response.text[:300]
    nb = response.json()
    sources = nb['metadata']['studio']['sha256']
    assert 'backend/services/trainers/preference.py' in sources
    assert 'backend/services/posttraining/preferences.py' in sources
    code = [cell['source'] for cell in nb['cells']]
    assert any('arxiv.org/abs/' + objective(name).paper in line for line in code)
    assert any('loss.backward()' in line and 'Gradients by response' in line for line in code)
    assert any('pipeline("check", example)' in line for line in code)
    assert 'START_TRAINING = False' in code[-1]
