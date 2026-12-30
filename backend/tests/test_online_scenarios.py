import pytest

from backend.services.datasets.text import load_records
from backend.services.environments.online import SCENARIOS, Episode


@pytest.mark.parametrize('name', SCENARIOS)
def test_registered_factory_produces_valid_tasks(name):
    scenario = SCENARIOS[name]
    row = scenario.task(5)
    assert row == scenario.task(5)
    assert row['prompt'] and row['answer']
    Episode({'metadata': row}, scenario.turns)


@pytest.mark.parametrize('name', ['warehouse', 'inventory', 'calculator'])
def test_create_and_interact(client, name):
    url = '/api/training/online-environments'
    assert name in {s['id'] for s in client.get(url).json()}
    result = client.post(url, json={'scenario': name, 'seed': 5, 'count': 3, 'validation': 2}).json()
    train, val = [load_records(result[key]) for key in ('train', 'validation')]
    assert len(train) == 3 and len(val) == 2
    assert len({r['messages'][-1]['content'] for r in train + val}) == 5
    for row in train + val:
        assert row['metadata']['observation_format'] == 'chat'
        assert row['messages'][-1]['role'] == 'user'
        assert len(row['messages']) == len(SCENARIOS[name].demonstration) + 1
        assert row['messages'][-2]['content'] != row['answer']
        episode = Episode(row, result['turns'])
        assert not episode.eligible(row['metadata'], [], row['answer'])
        if name == 'warehouse':
            aisle = episode.reset().split()[-1].rstrip('.')
            _, first = episode.step('ACT', aisle)
            code, last = episode.step('ACT', 'open')
            assert code.endswith(row['answer'])
            calls = [first, last]
        elif name == 'inventory':
            query = row['messages'][-1]['content'].split()[4].rstrip('.')
            key, first = episode.step('SEARCH', query)
            price, last = episode.step('LOOKUP', key)
            assert price.endswith(row['answer'])
            calls = [first, last]
        else:
            expr = row['messages'][-1]['content'].split('CALC ')[1].split(' and')[0]
            number, last = episode.step('CALC', expr)
            assert number == row['answer']
            calls = [last]
        assert episode.eligible(row['metadata'], calls, row['answer'])
        if name == 'inventory':
            assert not episode.eligible(row['metadata'], list(reversed(calls)), row['answer'])
        if name == 'calculator':
            _, wrong = episode.step('CALC', '1 * 1')
            assert not episode.eligible(row['metadata'], [wrong], row['answer'])
        assert not episode.eligible(row['metadata'], calls, '')
        with pytest.raises(ValueError):
            episode.step('UNKNOWN', 'x')


def test_mixed_scenarios_reproducible_across_training_ratios(client):
    from collections import Counter
    from pathlib import Path

    url = '/api/training/online-environments'
    parts = [
        {'scenario': 'warehouse', 'count': 7, 'validation': 3},
        {'scenario': 'calculator', 'count': 2, 'validation': 2},
        {'scenario': 'inventory', 'count': 1, 'validation': 1},
    ]

    def create(mix):
        response = client.post(url, json={'seed': 42, 'mix': mix})
        assert response.status_code == 200
        return response.json()

    first = create(parts)
    other = create(parts[::-1])
    assert first['turns'] == 4 and first['sizes'] == {'count': 10, 'validation': 6}
    for split in ('train', 'validation'):
        assert Path(first[split]).read_bytes() == Path(other[split]).read_bytes()
    train, val = (load_records(first[key]) for key in ('train', 'validation'))
    assert Counter(row['metadata']['task_name'] for row in train) == {
        'Warehouse': 7,
        'Calculator': 2,
        'Inventory': 1,
    }
    assert Counter(row['metadata']['task_name'] for row in val) == {
        'Warehouse': 3,
        'Calculator': 2,
        'Inventory': 1,
    }
    prompts = {row['messages'][-1]['content'] for row in train + val}
    assert len(prompts) == 16
    for row in train + val:
        metadata = row['metadata']
        assert metadata['policy_turn_limit'] == (3 if metadata['task_name'] == 'Calculator' else 4)
    changed = create([{**parts[0], 'count': 1}, *parts[1:]])
    assert Path(first['validation']).read_bytes() == Path(changed['validation']).read_bytes()


def test_invalid_mix_creates_no_files(client, workspace):
    first = {'scenario': 'warehouse', 'count': 1, 'validation': 1}
    second = {**first, 'scenario': 'inventory'}
    for mix in (
        [first],
        [first, first],
        [first, dict(second, scenario='invalid')],
        [first, dict(second, count=10000)],
        [first, dict(second, validation=512)],
        [first, dict(second, count=0)],
    ):
        assert client.post('/api/training/online-environments', json={'mix': mix}).status_code in (
            400,
            422,
        )
    for extra in ({'scenario': 'warehouse'}, {'count': 20}, {'validation': 5}):
        response = client.post(
            '/api/training/online-environments', json={'mix': [first, second], **extra}
        )
        assert response.status_code == 400
    assert not list((workspace / 'datasets/online').glob('*'))


def test_row_limit_keeps_calculator_turns_in_a_mixed_group():
    from types import SimpleNamespace

    import torch

    from backend.services.trainers.interaction import run_turns

    sample = {'metadata': {'policy_tools': ['CALC'], 'policy_turn_limit': 3}}
    tokenizer = SimpleNamespace(
        decode=lambda *args, **kwargs: 'CALC 2 + 3', encode=lambda *args, **kwargs: [5]
    )

    def respond(*args):
        return torch.tensor([2])

    answers, masks, lengths, traces = run_turns(tokenizer, [torch.tensor([2])], sample, 4, 50, respond)
    assert answers == [''] and lengths == [3] and len(traces[0]) == 2
    assert masks[0].tolist() == [1, 0, 1, 0, 1]
    sample['metadata']['policy_turn_limit'] = 0
    with pytest.raises(ValueError, match='policy_turn_limit'):
        run_turns(tokenizer, [torch.tensor([2])], sample, 4, 50, respond)
