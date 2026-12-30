import ast
import json
from types import SimpleNamespace

import pytest

from backend.services.pipeline_notebook import validate
from backend.services.posttraining import Objective, objective


def test_catalog_is_shared_and_rejects_unknown_policy(client, workspace):
    catalog = client.get('/api/training/objectives').json()
    assert {o['id'] for o in catalog} >= {'grpo', 'dapo', 'dr_grpo', 'sdpo', 'rank_grpo'}
    rank = next(o for o in catalog if o['id']=='rank_grpo')
    assert rank['native_only'] and rank['description_ru']
    for endpoint, stage in [('training','grpo'),('vlm','vlm_grpo')]:
        response = client.post(f'/api/{endpoint}/start', json={'stage':stage, 'grpo_algorithm':'not.a.module'})
        assert response.status_code == 422
    assert not list((workspace/'.runs').glob('*/config.json'))


def test_rank_objective_ties_and_policy_gradient():
    torch = pytest.importorskip('torch')
    from backend.services.vlm_grpo import native_config
    rl = native_config(dict(grpo_algorithm='rank_grpo',grpo_group_size=4,grpo_max_new_tokens=8,
        grpo_temperature=1.,grpo_clip_eps_low=.2,grpo_clip_eps_high=.2,grpo_kl_weight=0.))
    policy = objective('rank_grpo')
    rewards = torch.tensor([1.,2.,2.,9.])
    advantage = policy.advantages(rewards, rl)
    assert advantage.tolist() == [-1.,0.,0.,1.]
    assert not policy.advantages(torch.ones(4),rl).any()
    logps = torch.zeros(4,2,requires_grad=True)
    batch = SimpleNamespace(action_log_probs=logps.detach(), advantages=advantage[:,None],
                            action_mask=torch.ones_like(logps), log_probs_ref=None)
    loss,_ = policy.loss(None,rl)(logps,batch)
    loss.backward()
    assert logps.grad[0,0]>0>logps.grad[-1,0]


def test_extension_contract():
    torch = pytest.importorskip('torch')
    entry = Objective('demo','Demo','','',advantage=lambda r,c:r*2,loss_factory=lambda model,c:model)
    assert entry.loss(123,None)==123
    assert entry.advantages(torch.tensor([1.,2.]),None).tolist()==[2.,4.]
    for fn in (lambda r,c:r[0], lambda r,c:r*float('nan')):
        with pytest.raises(ValueError,match='advantages'):
            Objective('bad','Bad','','',advantage=fn).advantages(torch.ones(2),None)


@pytest.mark.parametrize('kind,stage,path',[
    ('llm','grpo','backend/services/llm_native_trainer.py'),
    ('llm','sft','models-at-home/homellm/app/trainer_worker.py'),
    ('llm','pretrain','models-at-home/homellm/training/pretrain.py'),
    ('llm','continual_pretrain','models-at-home/homellm/training/pretrain.py'),
    ('vlm','vlm_sft','models-at-home/homellm/training/vlm_sft.py'),
    ('vlm','vlm_pretrain','models-at-home/homellm/training/vlm_pretrain.py'),
    ('vlm','vlm_grpo','backend/services/vlm_native_trainer.py'),
    ('vla','vla_sft','backend/services/vla_training.py'),
])
def test_export_contract(client,workspace,kind,stage,path):
    import nbformat
    data = workspace/'train.jsonl'
    data.write_text('PRIVATE_DATASET_CONTENT')
    model = workspace/'base'
    model.mkdir()
    raw = dict(stage=stage,dataset_path=str(data),max_steps=7,experiment_name="x'\nprint(123)",
               grpo_algorithm='rank_grpo',grpo_group_size=4,api_key='never-include-this')
    if kind!='vla':
        raw['model_path']=str(model)
    r = client.post(f'/api/training/notebook/{kind}',json=raw)
    assert r.status_code==200,r.text[:300]
    nb = r.json()
    nbformat.validate(nb)
    assert 'PRIVATE_DATASET_CONTENT' not in r.text and 'never-include-this' not in r.text
    assert not list((workspace/'.runs').glob('*/config.json'))
    assert path in nb['metadata']['studio']['sha256']
    code = [c['source'] for c in nb['cells'] if c['cell_type']=='code']
    assert max(map(len,code)) < 100000
    assert 'START_TRAINING = False' in code[-1]
    params = ast.literal_eval(code[1].removeprefix('config = '))
    assert params['experiment_name']==raw['experiment_name']
    cfg,_ = validate(kind,params)
    assert cfg['stage']==stage and cfg['max_steps']==7 and cfg['data_path']==str(data)
    if stage.endswith('grpo'):
        assert 'backend/services/trainers/profile.py' in nb['metadata']['studio']['sha256']
        assert cfg['grpo_algorithm']=='rank_grpo'
        from backend.services.posttraining import objective
        method = objective(cfg['grpo_algorithm'])
        markdown = '\n'.join(c['source'] for c in nb['cells'] if c['cell_type']=='markdown')
        for field in method.guide.localized('ru').values():
            assert field in markdown
        assert 'rewards = ' + str(list(method.example_rewards)) in code
        assert any('def rank_advantage(' in c for c in code)
        assert any('class GRPOLoss(' in c for c in code)


def test_export_blocks_incompatible_worker_and_credentials(client,workspace):
    data = workspace/'train.jsonl'
    data.write_text('{}')
    request = dict(stage='grpo',model_path='base',dataset_path=str(data),grpo_algorithm='rank_grpo')
    for extra in (dict(parallel_mode='multi_gpu'),dict(grpo_reward_rules=[{'api_key':'secret'}])):
        response = client.post('/api/training/notebook/llm',json={**request,**extra})
        assert response.status_code==400
    assert not list((workspace/'.runs').glob('*/config.json'))


@pytest.mark.parametrize('async_rollout', [False, True, 'sglang','transformers'])
def test_export_interactive_and_prefetched_grpo(client, workspace, monkeypatch, async_rollout):
    from backend.services.trainers import prefetch
    monkeypatch.setattr(prefetch, 'find_spec', lambda name: object())
    monkeypatch.setattr(prefetch, 'sys', type('Platform', (), {'platform': 'linux'}))
    model = workspace / 'base'
    model.mkdir()
    data = workspace / 'tasks.jsonl'
    data.write_text('{"prompt":"color?","answer":"blue","lookup":{"sku42":"blue"}}')
    settings = dict(stage='grpo', dataset_path=str(data), model_path=str(model),
                    training_backend='models-at-home', grpo_algorithm='grpo', tuning_method='lora',
                    use_lora=True, gpu_ids=[0], mixed_precision='bf16', fp16_pure=False)
    if async_rollout:
        settings['policy_rollout_gpu'] = 1
        if isinstance(async_rollout,str):
            settings.update(policy_deterministic=async_rollout=='transformers',
                            policy_rollout_mode='async',policy_rollout_engine=async_rollout,policy_auto_scoring=True,policy_turns=3,
                            grpo_temperature=1.,grpo_prompt_batch_size=1,grpo_group_size=4,
                            grpo_train_batch_size=4,gradient_accumulation=1)
    else:
        settings.update(policy_turns=3, policy_token_budget=500)
    response = client.post('/api/training/notebook/llm', json=settings)
    assert response.status_code == 200, response.text[:300]
    nb = response.json()
    files = nb['metadata']['studio']['sha256']
    assert 'backend/services/trainers/prefetch.py' in files
    assert 'backend/services/trainers/interaction.py' in files
    assert ('models-at-home/homellm/training/rl/vllm_worker.py' in files) == (async_rollout is True)
    assert ('models-at-home/homellm/training/rl/transformers_worker.py' in files) == (async_rollout=='transformers')
    assert ('models-at-home/homellm/training/rl/sglang_worker.py' in files) == (async_rollout=='sglang')
    config = next(c['source'] for c in nb['cells'] if c['source'].startswith('config = '))
    restored = ast.literal_eval(config.removeprefix('config = '))
    for key in ('policy_turns', 'policy_token_budget', 'policy_rollout_gpu','policy_rollout_mode','policy_rollout_engine','policy_auto_scoring','policy_deterministic'):
        if key in settings:
            assert restored[key] == settings[key]
