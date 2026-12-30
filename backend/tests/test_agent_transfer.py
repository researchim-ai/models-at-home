"""Transfer tasks are solved via the same bounded tools as training."""

import random
from types import SimpleNamespace

import pytest

from backend.services.environments.online import SCENARIOS, Episode, play
from backend.services.trainers.transfer import (
    cases,
    finish_transfer,
    prepare_transfer,
    validate_transfer,
)


def config(**changes):
    return dict(
        {
            'stage': 'grpo',
            'grpo_algorithm': 'grpo',
            'grpo_reward_fn': 'exact_match',
            'policy_turns': 4,
            'grpo_max_new_tokens': 128,
            'policy_transfer_count': 2,
        },
        **changes,
    )


@pytest.mark.parametrize('name', ['linked', 'invoice', 'dispatch'])
def test_solve_from_observations(name):
    for seed in range(32):
        solve(name, seed)


def solve(name, seed):
    row = SCENARIOS[name].task(seed)
    assert not play(name, seed, [row['answer']])['passed']
    start = play(name, seed, [])
    actions = []

    def send(command):
        actions.append(command)
        step = play(name, seed, actions)['steps'][-1]
        assert step['ok']
        return step['observation']

    if name == 'dispatch':
        color = start['prompt'].split()[4]
        gates = dict(pair.split(' = ') for pair in start['initial'].split(', '))
        wrong = next(d for c, d in gates.items() if c != color)
        assert 'back' in send(f'ACT {wrong}')
        assert send('ACT back') == start['initial']
        assert 'scan' in send('ACT ' + gates[color])
        key = send('ACT scan').split()[-1]
        answer = send('LOOKUP ' + key)
    elif name == 'invoice':
        qty = start['prompt'].split()[1]
        price = send(f'LOOKUP item{seed}')
        answer = send(f'CALC {price} * {qty}')
    else:
        answer = f'ticket{seed}'
        for _ in range(3):
            answer = send('LOOKUP ' + answer)
    assert play(name, seed, actions + [answer])['passed']
    assert not play(name, seed, actions + ['wrong'])['passed']


def test_transfer_cases_are_disjoint_reproducible_and_require_correct_order():
    rows = list(cases(24))
    assert rows == list(cases(24))
    assert len({row['messages'][0]['content'] for row in rows}) == 72
    for row in rows:
        meta = row['metadata']
        assert meta['task_name'] not in SCENARIOS
        episode = Episode(row, 4)
        calls = []
        last = ''
        for tool, key in meta['required_calls']:
            if tool == 'CALC' and last:
                assert last.split()[-1] == key.split()[0]
            elif last:
                assert key == last
            last, trace = episode.step(tool, key)
            assert trace['found']
            calls.append(trace)
        assert last.split()[-1] == row['answer']
        assert Episode.eligible(meta, calls, row['answer'])
        assert not Episode.eligible(meta, calls[::-1], row['answer'])
        assert not Episode.eligible(meta, calls[1:], row['answer'])


@pytest.mark.parametrize(
    'changes',
    [
        {'stage': 'vlm_grpo'},
        {'policy_transfer_count': 25},
        {'policy_transfer_count': -1},
        {'policy_turns': 3},
        {'grpo_max_new_tokens': 127},
        {'grpo_reward_fn': 'custom'},
        {'parallel_mode': 'multi_gpu'},
        {'grpo_reward_rules': [{'type': 'length'}]},
        {'grpo_secondary_reward': {'weight': 1}},
        {'grpo_reward_recipe': {'terms': [1]}},
    ],
)
def test_reject_incompatible_settings(changes):
    with pytest.raises(ValueError):
        validate_transfer(config(**changes))
    validate_transfer(config(grpo_reward_rules=[{'type': 'exact_match'}]))


def fake_trainer():
    import torch

    trainer = SimpleNamespace(
        torch=torch,
        model=torch.nn.Linear(1, 1),
        config=config(),
        step=0,
        data=[],
        policy_stats={'eval_terms': {'kept': 1}},
        metrics={},
        _training_mode=lambda: None,
    )

    def collect(validation):
        assert trainer._in_validation
        trainer.model.eval()
        random.random()
        torch.rand(1)
        trainer.policy_stats['eval_terms'] = {}
        trainer._validation_trace = {'tools': ['CALC+'], 'answered': True, 'eligible': True}
        return int(trainer.step > 0), 8

    trainer._collect = collect
    return trainer


def test_transfer_isolated_paired_and_resumable():
    trainer = fake_trainer()
    stats = trainer.policy_stats
    state = random.getstate(), trainer.torch.random.get_rng_state()
    rows = prepare_transfer(trainer)
    assert trainer.policy_stats is stats and stats == {'eval_terms': {'kept': 1}}
    assert random.getstate() == state[0] and trainer.torch.equal(
        trainer.torch.random.get_rng_state(), state[1]
    )
    assert trainer.model.training
    resumed = fake_trainer()
    resumed.step = 3
    with pytest.raises(ValueError, match='baseline'):
        prepare_transfer(resumed)
    resumed._transfer_baseline = trainer._transfer_baseline
    assert prepare_transfer(resumed) == rows
    finish_transfer(resumed, rows)
    report = resumed.policy_stats['transfer']
    assert len(report['pairs']) == 6 and report['step'] == 3
    assert all(not p['before']['passed'] and p['after']['passed'] for p in report['pairs'])
    assert resumed.policy_stats['eval_terms'] == {'kept': 1}
    assert resumed.metrics['policy_transfer_phase'] is None


def test_transfer_rejects_reused_prompts_and_restores_state_on_error():
    trainer = fake_trainer()
    trainer._held_out = list(cases(1))
    with pytest.raises(ValueError, match='prompt'):
        prepare_transfer(trainer)
    trainer.data, trainer._held_out = trainer._held_out, []
    with pytest.raises(ValueError, match='prompt'):
        prepare_transfer(trainer)
    trainer.data = []
    trainer._collect = lambda validation: (0.25, 2)
    with pytest.raises(ValueError, match='binary'):
        prepare_transfer(trainer)
    assert not trainer._in_validation and trainer.policy_stats == {'eval_terms': {'kept': 1}}
    assert trainer.model.training and trainer.metrics['policy_transfer_phase'] is None


def test_demonstrations_use_only_training_prompts_and_replay_through_play(client):
    import json
    from pathlib import Path

    url = '/api/training/online-environments'
    names = ['warehouse', 'calculator', 'inventory', 'linked', 'invoice', 'dispatch']
    mix = [{'scenario': name, 'count': 3, 'validation': 2} for name in names]
    payload = {'seed': 127, 'mix': mix}
    assert 'demonstrations' not in client.post(url, json=payload).json()
    response = client.post(url, json=dict(payload, demonstrations=True))
    assert response.status_code == 200
    files = response.json()

    def read(key):
        return [json.loads(line) for line in Path(files[key]).read_text().splitlines()]

    demos = read('demonstrations')
    assert len(demos) == 18
    holdout = {row['prompt'] for row in read('validation')}
    sources = {SCENARIOS[name].task(i)['prompt']: (name, i) for i in range(127, 130) for name in names}
    for demo, row in zip(demos, read('train'), strict=True):
        assert set(demo) == {'messages'}
        messages = demo['messages']
        assert messages[0]['content'].splitlines()[0] == row['prompt']
        assert row['prompt'] not in holdout
        assert messages[-1]['content'] == row['answer']
        name, seed = sources[row['prompt']]
        actions = [m['content'] for m in messages if m['role'] == 'assistant']
        result = play(name, seed, actions)
        assert result['passed']
        assert [m['content'] for m in messages[2::2]] == [
            'Observation: ' + s['observation'] for s in result['steps'][:-1]
        ]


def test_single_calculator_keeps_its_turn_limit(client):
    import json
    from pathlib import Path

    files = client.post(
        '/api/training/online-environments',
        json={
            'scenario': 'calculator',
            'count': 1,
            'validation': 1,
            'demonstrations': True,
        },
    ).json()
    for key in ('train', 'validation'):
        assert json.loads(Path(files[key]).read_text())['policy_turn_limit'] == 3
    assert len(json.loads(Path(files['demonstrations']).read_text())['messages']) == 4
