"""Exercise the queued dependency chain without network access or model loading."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.services.datasets.text import load_records
from backend.services.environments.online import SCENARIOS, prepare_mix
from backend.services.lab import queue, series
from backend.services.trainers.curriculum import Curriculum
from backend.services.trainers.rounds import PracticeRounds, validate_plan


@pytest.fixture
def request_body(workspace, monkeypatch):
    from backend.services.benchmarking import runtime

    monkeypatch.setattr(runtime, 'runtime', lambda: {'ready': True})
    monkeypatch.setattr(queue, 'start_scheduler', lambda root: None)
    monkeypatch.setattr(queue, 'resources', lambda: {'gpus': [{'id': 1, 'total_gib': 24}]})
    model = workspace / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'fake')
    return {
        'model_path': str(model),
        'mix': [{'scenario': s, 'count': 6, 'validation': 2} for s in SCENARIOS],
        'gpu': 1,
        'interval': 4,
        'rounds': 3,
        'sft_steps': 10,
    }


def test_stages_attach_merged_weights_and_freeze_files(client, workspace, request_body):
    response = client.post('/api/lab/agent-pipeline', json=request_body)
    assert response.status_code == 200, response.text
    state = queue.state(workspace)
    assert state['enabled']
    sft, rl, bench = state['entries']
    assert response.json()['jobs'] == [r['id'] for r in state['entries']]
    assert rl['depends_on'] == sft['id'] and bench['depends_on'] == rl['id']
    assert sft['payload']['sft_train_on_completions_only'] and rl['payload']['merge_lora']
    assert len(load_records(sft['payload']['dataset_path'])) == len(SCENARIOS) * 6
    assert bench['gpu_id'] == 1 and bench['payload']['device'] == 'cuda'
    assert not series.resolve_snapshot(workspace, rl, sft)
    for index, (parent, child) in enumerate([(sft, rl), (rl, bench)]):
        parent.update(status='completed', run_id=f'job{index}')
        run = workspace / '.runs' / parent['run_id']
        run.mkdir()
        target = workspace / 'out' / parent['run_id'] / 'final_model'
        target.mkdir(parents=True)
        (run / 'config.json').write_text(json.dumps({'output_dir': str(target.parent)}))
        (target / 'config.json').write_text('{}')
        (target / 'adapter_model.safetensors').write_bytes(b'fake')
        with pytest.raises(ValueError, match='merged'):
            series.resolve_snapshot(workspace, child, parent)
        (target / 'model.safetensors').write_bytes(b'fake')
        assert series.resolve_snapshot(workspace, child, parent)
        assert child['payload']['model_path'] == str(target)
        if child is rl:
            assert child['payload']['base_model_path'] == str(target)
            assert child['payload']['tokenizer_path'] == str(target)


def test_failed_parent_blocks_every_child(client, workspace, request_body):
    assert client.post('/api/lab/agent-pipeline', json=request_body).is_success
    sft = queue.state(workspace)['entries'][0]
    queue.change(workspace, sft['id'], 'cancel')
    queue.tick(workspace)
    rows = queue.state(workspace)['entries']
    assert [r['status'] for r in rows] == ['stopped', 'error', 'error']
    assert not any(r['run_id'] for r in rows)


def test_pipeline_respects_paused_work(client, workspace, request_body):
    queue.enqueue(workspace, 'llm', {}, 'paused', 0, 1, 'cuda')
    response = client.post('/api/lab/agent-pipeline', json=request_body)
    assert response.status_code == 400 and 'paused' in response.text
    assert not queue.state(workspace)['enabled'] and len(queue.state(workspace)['entries']) == 1


@pytest.mark.parametrize(
    'bad',
    [
        {'rounds': 1},
        {'tasks': ['unknown']},
        {'tasks': ['arc_easy', 'arc_easy']},
        {'gpu': 2},
        {'memory_gib': 25},
        {'interval': 0},
        {'transfer': 25},
        {'mix': []},
        {'model_path': 'missing'},
    ],
)
def test_bad_pipeline_leaves_queue_empty(client, workspace, request_body, bad):
    response = client.post('/api/lab/agent-pipeline', json={**request_body, **bad})
    assert response.status_code >= 400 and not queue.state(workspace)['entries']


def test_replay_preserves_task_changes_wording_and_resumes(tmp_path, request_body):
    files = prepare_mix(tmp_path, request_body['mix'], 42, varied=True)
    data = load_records(files['train'])
    cfg = {
        'stage': 'grpo',
        'policy_round_steps': 4,
        'max_steps': 12,
        'policy_turns': 6,
        'policy_curriculum': True,
        'grpo_algorithm': 'grpo',
        'grpo_reward_fn': 'exact_match',
        'grpo_group_size': 4,
        'grpo_prompt_batch_size': 1,
        'grpo_train_batch_size': 4,
        'gradient_accumulation': 1,
        'grpo_max_prompts': 12,
        'policy_error_replay': True,
        'policy_fade_demos': True,
        'policy_eval_threshold': 0.5,
    }
    validate_plan({**cfg, 'val_data_path': files['validation']})

    def setup(stats, step):
        return SimpleNamespace(
            data=deepcopy(data),
            step=step,
            config=cfg,
            pending=[],
            cursor=step,
            _held_out=load_records(files['validation']),
            metrics={},
            policy_stats=stats,
            curriculum=Curriculum(data, range(len(data)), stats),
        )

    job = setup({}, 0)
    rounds = PracticeRounds(job)
    job.curriculum.observe(1, [0, 0, 0, 0], 0.5)
    job.curriculum.observe(2, [1, 1, 1, 1], 0.5)
    job.policy_stats['latest_cases'] = [{'task': data[2]['metadata']['task_name'], 'passed': False}]
    job.step = job.cursor = 4
    rounds.advance(job)
    assert sum(len(row['messages']) == 1 for row in job.data) == len(data) // 2
    assert job.data[1]['answer'] == data[1]['answer']
    assert job.data[1]['metadata']['prompt'] != data[1]['metadata']['prompt']
    assert job.policy_stats['practice']['upcoming'] == [1]
    resumed = setup(deepcopy(job.policy_stats), 4)
    restored = PracticeRounds(resumed)
    assert resumed.data == job.data and resumed.curriculum.next(4) == job.curriculum.next(4) == 1
    resumed.curriculum.observe(1, [1, 1, 1, 1], 0.5)
    resumed.step = resumed.cursor = 8
    restored.advance(resumed)
    assert resumed.policy_stats['practice']['upcoming'] == []
    assert all(len(row['messages']) == 1 for row in resumed.data)
    assert resumed._held_out == load_records(files['validation'])


def test_varied_data_never_changes_holdout(tmp_path, request_body):
    regular = prepare_mix(tmp_path, request_body['mix'], 55)
    varied = prepare_mix(tmp_path, request_body['mix'], 55, varied=True)
    assert Path(regular['validation']).read_bytes() == Path(varied['validation']).read_bytes()
    assert Path(regular['train']).read_bytes() != Path(varied['train']).read_bytes()


def test_retries_do_not_replace_the_initial_task_sweep():
    stats = {'practice': {'draws': 0, 'next_retry': 1, 'upcoming': [0], 'errors': {}}}
    data = [{'metadata': {'task_name': name}} for name in ('A', 'B', 'C')]
    scheduler = Curriculum(data, range(3), stats)
    assert [scheduler.next(cursor) for cursor in range(4)] == [0, 0, 1, 2]


def test_requires_exact_match_for_replay():
    with pytest.raises(ValueError, match='Exact Match'):
        validate_plan(
            {
                'policy_round_steps': 4,
                'policy_error_replay': True,
                'grpo_reward_fn': 'exact_match',
                'grpo_reward_rules': [{'type': 'length'}],
            }
        )
