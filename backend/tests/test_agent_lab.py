from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from backend.services.environments.online import SCENARIOS, Scenario, play, register_scenario
from backend.services.trainers.curriculum import Curriculum
from backend.services.trainers.policy import selected_tokens


def test_play_uses_real_transitions_undo_and_final_gate(client):
    endpoint = '/api/training/online-environments/play'

    def send(*actions, scenario='warehouse'):
        return client.post(endpoint, json=dict(scenario=scenario, actions=actions, seed=3))

    start = send().json()
    assert 'answer' not in start and not start['done']
    direction = 'ACT ' + start['initial'].split()[-1].rstrip('.')
    assert not send('ACT open').json()['steps'][0]['ok']
    opened = send(direction, 'ACT open').json()
    code = opened['steps'][-1]['observation'].split()[-1]
    assert not send(code).json()['passed']
    assert send(direction, 'ACT open', code).json()['passed']
    assert send(direction, 'ACT open', code, 'again').status_code == 400
    assert send('a' * 129).status_code == 400
    assert send(scenario='unknown').status_code == 400
    assert send(*(['ACT north'] * 33)).status_code == 422
    assert send().json() == start


def test_scenario_extension(monkeypatch):
    from backend.services.environments import online

    monkeypatch.setattr(online, 'SCENARIOS', SCENARIOS.copy())
    spec = Scenario(
        'Blue', 2, ('LOOKUP',), lambda rng, seed: ('Color?', 'blue', {'lookup': {'a': 'blue'}})
    )
    register_scenario('color', spec)
    assert play('color', 1, ['LOOKUP a', 'blue'])['passed']
    assert not play('color', 1, ['LOOKUP wrong', 'blue'])['passed']
    for name in ('color', '../outside'):
        with pytest.raises(ValueError):
            register_scenario(name, spec)


def test_curriculum_adapts_without_losing_coverage_and_resumes():
    data = [{'metadata': {'task_name': name}} for name in ('a', 'b', 'a', 'c')]
    stats = {}
    scheduler = Curriculum(data, range(4), stats)
    assert [scheduler.next(i) for i in range(3)] == [0, 1, 3]
    for i in range(3, 63):
        index = scheduler.next(i)
        scheduler.observe(index, [0, int(index == 1)], 0.5)
    rows = stats['curriculum']
    assert rows['b']['draws'] > rows['a']['draws'] >= 6
    assert rows['c']['draws'] >= 6 and rows['b']['mixed'] == rows['b']['groups']
    restored = Curriculum(data, range(4), deepcopy(stats))
    assert [scheduler.next(i) for i in range(63, 80)] == [restored.next(i) for i in range(63, 80)]
    with pytest.raises(ValueError, match='2–64'):
        Curriculum(data, [0, 2], {})
    with pytest.raises(ValueError, match='task_name'):
        Curriculum([{'metadata': {}}], [0], {})


def test_next_mix_retains_original_holdout(tmp_path):
    from backend.services.datasets.text import load_records
    from backend.services.environments.online import prepare_mix
    from pathlib import Path

    parts = [
        dict(scenario='warehouse', count=4, validation=3),
        dict(scenario='inventory', count=2, validation=2),
    ]
    result = prepare_mix(tmp_path, parts, 579)
    rows = load_records(result['train'])
    state = Curriculum(rows, range(len(rows)), {}).state
    assert state['Warehouse']['split'] == {'seed': 579, 'validation': 3}
    assert state['Inventory']['split'] == {'seed': 579, 'validation': 2}
    parts[0]['count'] = 35
    changed = prepare_mix(tmp_path, parts, state['Warehouse']['split']['seed'])
    assert Path(result['validation']).read_bytes() == Path(changed['validation']).read_bytes()


def test_chunked_logprobs_match_dense_gradients():
    logits = torch.randn(2, 7, 23, requires_grad=True)
    labels = torch.randint(0, 23, (2, 7))
    dense = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    actual = selected_tokens(logits, labels, max_elements=2 * 2 * 23)
    torch.testing.assert_close(actual, dense)

    def gradient(output):
        return torch.autograd.grad(output.square().sum(), logits)[0]

    torch.testing.assert_close(gradient(actual), gradient(dense))
    with torch.no_grad():
        torch.testing.assert_close(selected_tokens(logits, labels, 1), dense)


def test_visual_agent_keeps_pixels_masks_tool_tokens_and_checks_required_calls(monkeypatch):
    from homellm.training import vlm_data
    from backend.services.vlm_native_trainer import NativeVLMTrainer
    from backend.services.vlm_runtime import policy_metadata

    monkeypatch.setattr(vlm_data, 'load_image', lambda _: object())
    cfg = dict(
        stage='vlm_grpo',
        training_backend='models-at-home',
        mixed_precision='no',
        policy_turns=3,
        policy_record_observations=True,
    )
    meta = dict(policy_tools=['CALC'], required_calls=[['CALC', '4 * 2']], task_name='multiply')
    with pytest.raises(ValueError, match='multiple'):
        policy_metadata(meta, dict(cfg, policy_turns=1))
    row = dict(
        metadata=policy_metadata(meta, cfg),
        image_refs=['example.png'],
        messages=[
            dict(role='user', content=[dict(type='image'), dict(type='text', text='Multiply')]),
            dict(role='assistant', content=[dict(type='text', text='8')]),
        ],
    )
    pixels = torch.randn(2, 3)
    tokenizer = SimpleNamespace(
        pad_token_id=0,
        decode=lambda ids, **_: 'CALC 4 * 2' if ids[0] == 4 else '8',
        encode=lambda text, **_: [5, 6],
    )
    trainer = object.__new__(NativeVLMTrainer)
    trainer.torch = torch
    trainer.processor = SimpleNamespace(tokenizer=tokenizer)
    trainer.config = cfg
    trainer.data = [row]
    trainer.cursor = 0
    trainer.rl = SimpleNamespace(max_new_tokens=16, temperature=1.0, group_size=2)
    trainer._training_mode = lambda: None
    trainer._encode = lambda *_: dict(
        input_ids=torch.tensor([[7, 1]]), pixel_values=pixels, mm_token_type_ids=torch.tensor([[1, 0]])
    )
    trainer.reward = lambda answers, refs: [float(a == r) for a, r in zip(answers, refs)]

    def generate(
        input_ids, pixel_values, suppress_tokens, num_return_sequences, mm_token_type_ids, **kwargs
    ):
        assert pixel_values is pixels and suppress_tokens == [7, 9]
        assert mm_token_type_ids.shape == input_ids.shape
        outputs = [[4, 2], [8, 2]][:num_return_sequences] if input_ids.size(1) == 2 else [[8, 2]]
        return torch.cat((input_ids.repeat(num_return_sequences, 1), torch.tensor(outputs)), 1)

    trainer.model = SimpleNamespace(
        device='cpu',
        eval=lambda: None,
        generate=generate,
        config=SimpleNamespace(image_token_id=7, video_token_id=9),
        generation_config=SimpleNamespace(eos_token_id=2),
    )

    def record(inputs, completions, texts, rewards, **kwargs):
        assert trainer.turn_masks[0].tolist() == [1, 1, 0, 0, 1, 1]
        assert trainer.turn_calls[0][0]['observation'] == '8'
        assert trainer.turn_lengths == [4, 2]
        assert texts == ['8', '8'] and rewards.tolist() == [1, 0]
        return True

    trainer._record_group = record
    assert trainer._collect()
    saved = deepcopy(trainer.policy_stats)
    assert trainer._collect(validation=row) == (1.0, 4)
    assert trainer.policy_stats == saved and trainer.cursor == 1
