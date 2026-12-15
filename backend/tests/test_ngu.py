import json
from pathlib import Path

import pytest
import torch

from backend.routes.environments import Collection, ngu_notebook
from backend.services.environments.collector import collect, probe
from backend.services.environments.ngu import (
    Agent, EpisodicMemory, Moments, check_space, inverse_transform, retrace, transform,
)


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_novelty_and_lifetime():
    distances = Moments()
    memory = EpisodicMemory(torch.zeros(2), 3, distances)
    first = memory.visit(torch.ones(2), True)
    repeat = memory.visit(torch.ones(2), True)
    assert first > repeat > 0
    assert EpisodicMemory(torch.zeros(2), 1, distances).visit(torch.ones(2), False) > repeat
    assert distances.count == 3
    errors = Moments()
    errors.add(1)
    errors.add(3)
    assert [errors.multiplier(x) for x in [0, 3, 10]] == [1, 2, 5]


def test_retrace_terminal_truncation_padding_and_non_greedy_cut():
    x = torch.tensor([-300., -1., 0., 1., 300.])
    torch.testing.assert_close(inverse_transform(transform(x)), x)
    q = torch.tensor([[[2., 1.], [4., 1.], [6., 1.]]]).repeat(3, 1, 1)
    actions = torch.tensor([[0, 0], [0, 1], [0, 0]])
    rewards = torch.tensor([[1., 8.], [1., 8.], [1., 0.]])
    discounts = torch.tensor([[.5, 0.], [.5, .5], [.5, 0.]])
    mask = torch.tensor([[True, True], [True, True], [True, False]])
    y = retrace(q, q, actions, rewards, discounts, mask)
    torch.testing.assert_close(y, torch.tensor([[4.9, 8.], [3., 11.], [3., 0.]]))


def test_agent_learning_and_frozen_evaluation(tmp_path):
    agent = Agent(2, 3, 123)
    def snapshot(module):
        return torch.cat([p.detach().flatten() for p in module.parameters()])
    modules = [agent.q, agent.curiosity.encoder, agent.curiosity.predictor, agent.curiosity.random_target]
    before = list(map(snapshot, modules))
    agent.reset([0, 0], 24, training=True)
    for i in range(24):
        agent.observe(agent.act(), [i, 1], .1, i == 23)
    agent.learn()
    assert [torch.equal(a, snapshot(m)) for a, m in zip(before, modules)] == [False, False, False, True]
    path = tmp_path / 'agent.pt'
    agent.save(path)
    restored = Agent.load_policy(path)
    before = list(map(snapshot, modules))
    counts = agent.errors.count, agent.distances.count, agent.updates
    for model in [agent, restored]:
        model.reset([0, 0], 10)
        for i in range(10):
            model.observe(model.act(), [i, 1], .1, i == 9)
        model.learn()
    assert restored.actions == agent.actions and restored.intrinsic == agent.intrinsic
    assert (agent.errors.count, agent.distances.count, agent.updates) == counts
    assert all(torch.equal(a, snapshot(m)) for a, m in zip(before, modules))


def test_collection_and_notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = Collection(policy='ngu', episodes=5, max_steps=17, image_size=32)
    assert probe(req.model_dump())['ready']
    result = collect(req.model_dump(), tmp_path/'grid', tmp_path/'metrics.json')
    assert result['ngu']['updates'] and result['ngu']['validation_return'] == result['returns'][-1]
    assert result['ngu']['evaluated'] == 1
    assert result['ngu']['grid_wins'] == int(result['returns'][-1] > 0)
    for split in ['train', 'val']:
        for row in map(json.loads, Path(result['dataset_paths']['world_' + split]).read_text().splitlines()):
            assert row['training_rewards'] == pytest.approx([r + row['ngu_beta'] * b for r, b in zip(row['rewards'], row['intrinsic_rewards'])])
            if split == 'val':
                assert row['ngu_beta'] == 0
    scope = {}
    for cell in ngu_notebook(req, 'ru')['cells']:
        if cell['cell_type'] == 'code':
            exec(''.join(cell['source']), scope)
    assert scope['returns'] == result['returns']
    assert torch.equal(scope['policy'].q.value.weight, Agent.load_policy(result['ngu']['checkpoint']).q.value.weight)


def test_unsupported_and_private_url():
    for spec, dim in [({'type': 'continuous'}, 1), ({'type': 'discrete', 'n': 2}, 0)]:
        with pytest.raises(ValueError, match='NGU'):
            check_space(spec, dim)
    req = Collection(policy='ngu', adapter='http', base_url='https://private.example')
    assert 'private.example' not in json.dumps(ngu_notebook(req))


def test_gym(tmp_path):
    pytest.importorskip('gymnasium')
    pytest.importorskip('pygame')
    c = Collection(policy='ngu', adapter='gymnasium', episodes=5, max_steps=20).model_dump()
    assert collect(c, tmp_path/'gym', tmp_path/'metrics.json')['ngu']['updates'] > 0
    with pytest.raises(ValueError, match='discrete'):
        probe(dict(c, env_id='Pendulum-v1'))
