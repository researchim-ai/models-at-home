import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.services.trainers.evaluation import held_out_rows, evaluation_signature
from backend.services.trainers.update import PolicyUpdate
from backend.services.datasets.text import load_records


class Probe(PolicyUpdate):
    def __init__(self, path):
        self.config = dict(stage='grpo', val_data_path=str(path), eval_steps=2, policy_eval_limit=2,
                           policy_eval_threshold=.9, grpo_algorithm='ngu', ngu_threshold=.5)
        self.model = torch.nn.Linear(1, 1)
        self.torch = torch
        self.step = self.cursor = 0
        self.objective = SimpleNamespace(mode='rollout')
        self.data = [{'messages': [{'role': 'user', 'content': 'training'}]}]
        self.metrics = SimpleNamespace(update=lambda **kw: None)

    def _training_mode(self):
        self.model.train()

    def _collect(self, *, validation):
        self.model.eval()
        assert not torch.is_grad_enabled()
        assert validation['messages'][0]['content'] != validation['answer']
        random.random()
        np.random.rand()
        torch.rand(1)
        return (.5 if self.step else .25), 3


def test_baseline_periodic_final_and_resume(tmp_path):
    path = tmp_path / 'val.jsonl'
    path.write_text('{"prompt":"a","answer":"1"}\n{"prompt":"b","answer":"2"}\n')
    trainer = Probe(path)
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    for step in range(4):
        trainer.step = step
        trainer._evaluate(force=step in (0, 3))
    trainer._evaluate(force=True)
    stats = trainer.policy_stats
    assert [row['step'] for row in stats['history']] == [0, 2, 3]
    assert [row['passed'] for row in stats['history']] == [0, 2, 2]
    assert stats['best']['step'] == 2 and stats['best']['tokens'] == 6
    assert trainer.cursor == 0 and trainer.model.training
    assert torch.equal(torch.get_rng_state(), rng[0]) and random.getstate() == rng[1]
    np.testing.assert_equal(np.random.get_state(), rng[2])
    assert 'groups' not in stats and not trainer.ngu_queue.waiting


def test_distinct_prompt_guard_and_signature(tmp_path):
    path = tmp_path / 'val.jsonl'
    path.write_text('{"prompt":"training","answer":"another"}\n')
    trainer = Probe(path)
    with pytest.raises(ValueError, match='overlaps'):
        held_out_rows(trainer)
    path.write_text('{"prompt":"a","answer":"1"}\n'*2)
    with pytest.raises(ValueError, match='Duplicate'):
        held_out_rows(trainer)
    before, after = {}, {}
    evaluation_signature(trainer.config, before)
    path.write_text('{"prompt":"a","answer":"2"}\n')
    evaluation_signature(trainer.config, after)
    assert before['validation_sha256'] != after['validation_sha256']
    assert load_records(path, limit=1)[0]['answer'] == '2'


@pytest.mark.parametrize('kind,stage', [('llm','grpo'),('vlm','vlm_grpo')])
def test_export_guard_and_settings(client, workspace, kind, stage):
    train = workspace/'train.jsonl'
    train.write_text('{"prompt":"train","answer":"1"}')
    val = workspace/'val.jsonl'
    val.write_text('{"prompt":"private-eval","answer":"2"}')
    model = workspace/'model'
    model.mkdir()
    raw = dict(stage=stage, model_path=str(model), dataset_path=str(train),
               val_data_path=str(val), eval_steps=3, policy_eval_limit=7, grpo_algorithm='ngu')
    url = '/api/training/notebook/' + kind
    result = client.post(url, json=raw)
    assert result.status_code == 200, result.text[:300]
    assert 'private-eval' not in result.text
    assert 'backend/services/trainers/evaluation.py' in result.json()['metadata']['studio']['sha256']
    assert "'policy_eval_limit': 7" in result.text
    for patch in [dict(val_data_path=str(train)), dict(grpo_algorithm='dpo'), dict(policy_eval_limit=0)]:
        assert client.post(url, json={**raw, **patch}).status_code in (400,422)


def test_best_is_independent_of_patience_and_resume(tmp_path):
    trainer = Probe(tmp_path / 'unused')
    trainer.config.update(policy_patience=2, policy_min_delta=.1, policy_save_best=True,
                          output_dir=str(tmp_path), max_steps=9)
    saved = []
    trainer._save = lambda path, state, best: saved.append((path.name, state, best))
    for step, reward in enumerate([.2, .21, .22]):
        trainer.step = step
        assert trainer._track_validation(dict(step=step, reward=reward)) == (step == 2)
        if step == 1:
            trainer._restore_policy_stats({'policy_stats': dict(trainer.policy_stats)})
            assert trainer.policy_stats['stalled'] == 1
    assert saved == [(f'best-step-{i}', False, True) for i in range(3)]
    trainer._restore_policy_stats({'policy_stats': dict(trainer.policy_stats)})
    assert trainer.policy_stats['stalled'] == 0 and trainer.policy_stats['best']['step'] == 2
    assert trainer.policy_stats['best_path'].endswith('best-step-2')


def test_shared_token_budget_does_not_limit_validation(tmp_path):
    trainer = Probe(tmp_path / 'unused')
    trainer.config['policy_token_budget'] = 11
    trainer.rl = SimpleNamespace(max_new_tokens=8, group_size=2)
    trainer.metrics.metrics = {}
    trainer.ngu_job = SimpleNamespace(tokens=0)
    trainer.config['ngu_token_budget'] = 8
    assert trainer._generation_limit() == 4
    trainer._record_cost(torch.tensor([0., .1]), [range(4), range(3)])
    assert trainer._generation_limit() == 2
    trainer._record_cost(torch.tensor([0., 1.]), [range(2), range(1)])
    assert trainer._budget_empty() and trainer.policy_stats['tokens'] == 10
    assert trainer.policy_stats['at_limit'] == trainer.policy_stats['groups'] == 2
    trainer._in_validation = True
    assert trainer._generation_limit() == 8


@pytest.mark.parametrize('kind', ['llm', 'vlm'])
def test_term_diagnostics_separate_training_and_evaluation(tmp_path, kind):
    from backend.services.rewards.text import build_reward
    from backend.services.rewards.vision import reward_function
    trainer = Probe(tmp_path / 'unused')
    recipe = dict(terms=[dict(id='exact_match',weight=2.), dict(id='contains',weight=-.25)])
    if kind == 'llm':
        fn = build_reward(dict(grpo_reward_recipe=recipe), observe=trainer._observe_reward)
        score = lambda answer: fn(answer, 'red')
    else:
        fn = reward_function('exact_match', recipe=recipe, observe=trainer._observe_reward)
        score = lambda answer: fn([answer], ['red'])[0]
    assert score('red') == 1.75
    assert score('blue') == 0.
    trainer._in_validation = True
    assert score('red') == 1.75
    assert trainer.policy_stats['train_terms']['1. exact_match']['mean'] == 1.
    assert trainer.policy_stats['eval_terms']['2. contains']['mean'] == -.25


def test_task_breakdown_reuses_holdout_answers(tmp_path):
    path = tmp_path / 'tasks.jsonl'
    path.write_text('{"prompt":"a","answer":"1","task_name":"math"}\n{"prompt":"b","answer":"2","task_name":"code"}\n')
    trainer = Probe(path)
    trainer._evaluate(force=True)
    point = trainer.policy_stats['history'][0]
    assert point['tokens'] == 6
    assert point['tasks'] == [dict(name=name, count=1, passed=0, reward=.25) for name in ('math','code')]


def test_validation_pairs_survive_resume_and_discard_raw_content(tmp_path):
    path = tmp_path / 'val.jsonl'
    path.write_text('{"prompt":"private prompt","answer":"secret","task_name":"Task"}\n')
    trainer = Probe(path)
    trainer._evaluate(force=True)
    stats = trainer.policy_stats
    assert stats['baseline_cases'] == [{'passed':False,'reward':.25,'task':'Task','tokens':3}]
    resumed = Probe(path)
    resumed._restore_policy_stats({'policy_stats':stats})
    resumed.step=2
    resumed._evaluate(force=True)
    assert resumed.policy_stats['latest_cases'][0]['passed'] is True
    assert not resumed.policy_stats['baseline_cases'][0]['passed']
    assert 'private prompt' not in str(stats) and 'secret' not in str(stats)
    del stats['baseline_cases']
    resumed.step=4
    resumed._evaluate(force=True)
    assert 'baseline_cases' not in stats
