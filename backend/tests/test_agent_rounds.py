from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch

from backend.services.datasets.text import load_records
from backend.services.environments.online import prepare_mix
from backend.services.trainers.curriculum import Curriculum
from backend.services.trainers.frames import resolve_frames, with_frames
from backend.services.trainers.rounds import PracticeRounds, validate_plan
from backend.services.trainers.replicas import shard_order, validate_config


def trainer(tmp_path):
    files = prepare_mix(
        tmp_path, [dict(scenario=s, count=5, validation=2) for s in ('warehouse', 'inventory')], 99
    )
    data = load_records(files['train'])
    cfg = dict(
        stage='grpo',
        policy_round_steps=3,
        max_steps=9,
        policy_turns=4,
        policy_curriculum=True,
        grpo_algorithm='grpo',
        val_data_path=files['validation'],
        policy_eval_limit=4,
        grpo_group_size=4,
        grpo_prompt_batch_size=1,
        grpo_train_batch_size=4,
        grpo_max_prompts=9,
        gradient_accumulation=1,
        training_backend='models-at-home',
        tuning_method='lora',
        parallel_mode='single',
        mixed_precision='bf16',
        optimizer='adamw',
    )
    order = list(range(len(data)))
    stats = {}
    return SimpleNamespace(
        config=cfg,
        objective=SimpleNamespace(mode='rollout'),
        data=data,
        order=order,
        policy_stats=stats,
        step=0,
        pending=[],
        curriculum=Curriculum(data, order, stats),
        metrics=SimpleNamespace(update=lambda **_: None),
    )


def test_round_replaces_data_after_evaluation_and_restores_exactly(tmp_path):
    job = trainer(tmp_path)
    validate_plan(job.config)
    rounds = PracticeRounds(job)
    original = deepcopy(job.data)
    job.step = 2
    rounds.advance(job)
    assert job.data == original
    job.step = 3
    for i, example in enumerate(job.data):
        success = int(example['metadata']['task_name'] == 'Warehouse')
        job.curriculum.observe(i, [success, success], 0.5)
    job.policy_stats['latest_cases'] = [{'task': 'Warehouse', 'passed': False}] * 50
    rounds.advance(job)
    assert job.curriculum.boost['Inventory'] > job.curriculum.boost['Warehouse']
    assert not {x['metadata']['prompt'] for x in job.data}.intersection(
        x['metadata']['prompt'] for x in original + job._held_out
    )
    restored = trainer(tmp_path)
    restored.policy_stats = deepcopy(job.policy_stats)
    restored.curriculum = Curriculum(restored.data, restored.order, restored.policy_stats)
    restored.step = 3
    resumed = PracticeRounds(restored)
    resumed.advance(restored)
    assert len(resumed.history) == 1 and restored.data == job.data
    assert restored.curriculum.boost == job.curriculum.boost
    restored.step = 9
    resumed.advance(restored)
    assert len(resumed.history) == 1


@pytest.mark.parametrize(
    'bad',
    [
        {'policy_curriculum': False},
        {'grpo_max_prompts': 8},
        {'policy_turns': 1},
        {'policy_round_steps': 9},
        {'max_steps': 193},
        {'gradient_accumulation': 2},
        {'val_data_path': None},
        {'grpo_algorithm': 'ngu'},
    ],
)
def test_bad_plan_fails_before_training(tmp_path, bad):
    with pytest.raises(ValueError):
        validate_plan({**trainer(tmp_path).config, **bad})


def test_shards_keep_all_categories_on_each_rank(tmp_path):
    job = trainer(tmp_path)
    validate_config(job.config)
    left, right = (set(shard_order(job, rank, 2)) for rank in [0, 1])
    assert not left & right and left | right == set(job.order)
    assert all(
        len({job.data[i]['metadata']['task_name'] for i in shard}) == 2 for shard in [left, right]
    )
    with pytest.raises(ValueError):
        shard_order(job, 0, 6)
    for bad in [dict(policy_patience=1), dict(policy_rollout_gpu=0), dict(mixed_precision='fp16')]:
        with pytest.raises(ValueError):
            validate_config({**job.config, **bad})


def test_state_images_stay_in_dataset_and_follow_only_the_selected_turn(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (tmp_path / 'private.png').touch()
    (data / 'frame.png').touch()
    (data / 'link.png').symlink_to(tmp_path / 'private.png')
    base = dict(environment={'states': {'s': {}}}, policy_tools=['ACT'])
    for path in ('../private.png', 'link.png', 'missing.png', str(tmp_path / 'private.png')):
        with pytest.raises(ValueError):
            resolve_frames(dict(base, state_images={'s': path}), data)
    meta = dict(base, state_images={'s': 'frame.png'})
    resolve_frames(meta, data)
    assert meta['state_images'] == {'s': str(data / 'frame.png')}
    inputs = dict(
        input_ids=torch.tensor([[3, 4, 5, 3]]),
        mm_token_type_ids=torch.tensor([[1, 0, 0, 0]]),
        pixel_values=torch.tensor([[1.0]]),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
    )
    frame = dict(
        tokens=[5, 3, 6], pixel_values=torch.tensor([[2.0]]), image_grid_thw=torch.tensor([[1, 1, 1]])
    )
    full = with_frames(inputs, [frame])
    assert full['pixel_values'].flatten().tolist() == [1, 2]
    assert full['mm_token_type_ids'].tolist() == [[1, 0, 0, 1]]
    assert with_frames(inputs, []) is inputs and inputs['pixel_values'].numel() == 1


def test_visual_tasks_api_and_assets(client, workspace):
    import json
    from pathlib import Path
    from backend.services.vlm_runtime import policy_metadata
    from backend.services.environments.online import Episode

    def request(count):
        result = client.post('/api/vlm/visual-tasks', json=dict(seed=42, count=count, validation=6))
        assert result.status_code == 200
        return result.json()

    def read(path):
        pixels = set()
        cfg = dict(stage='vlm_grpo', policy_turns=3, grpo_algorithm='grpo')
        for line in Path(path).read_text().splitlines():
            record = json.loads(line)
            meta = policy_metadata(record, cfg)
            resolve_frames(meta, Path(path).parent)
            episode = Episode(dict(metadata=meta), 3)
            assert not episode.eligible(meta, [], record['answer'])
            _, call = episode.step('ACT', 'open')
            assert episode.eligible(meta, [call], record['answer'])
            pixels.add(Path(meta['state_images'][call['next_state']]).read_bytes())
        return pixels

    split = request(10)
    train, val = read(split['train']), read(split['validation'])
    assert len(train) == 10 and len(val) == 6 and not train & val
    assert val == read(request(16)['validation'])
    assert client.post('/api/vlm/visual-tasks', json=dict(count=100000)).status_code == 422
