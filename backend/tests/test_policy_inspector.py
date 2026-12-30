import json
from types import SimpleNamespace

import pytest
import torch

from backend.services.trainers.inspector import Inspector, KEEP, combine_retries, group_info, snapshots


def trainer(directory):
    return SimpleNamespace(step=4, rl=SimpleNamespace(clip_eps_low=.2, clip_eps_high=.3),
                           objective=SimpleNamespace(id='grpo'), metrics=SimpleNamespace(log_path=directory/'metrics.json'))


def experience():
    return SimpleNamespace(prompt_id=9, prompt_length=1, sequences=torch.tensor([100, 1, 2, 3]),
                           action_mask=torch.tensor([1, 0, 1]), returns=torch.tensor([.75]),
                           advantages=torch.tensor([.5]), completion_text='answer',
                           log_probs_ref=None, action_log_probs=torch.tensor([-1., -1., -1.]))


def test_masked_update_and_replay_across_split_batches(client, workspace):
    directory=workspace/'.runs'/'llm_1'
    job=trainer(directory)
    job.tokenizer=SimpleNamespace(convert_ids_to_tokens=lambda ids:['red','query','blue'])
    trace=Inspector(job)
    item=experience()
    group_info([experience(), item], torch.tensor([.1,.75]), 2, [None, [-2.,-1.,-1.]])
    sidecar=dict(index=7, prompt=[dict(role='user', content=[
        dict(type='image',image='never store'),dict(type='text',text='What color?')])])
    trace.observe(item,item,torch.tensor([[-1.,-10.,-.5]],requires_grad=True),torch.tensor(2.),.25,sidecar)
    trace.save(job)
    path='/api/training/runs/llm_1/policy-steps'
    result=client.get(path).json()
    assert result['steps']==[5]
    data=result['snapshot']
    assert data['max_age']==2 and data['tokens']==2 and data['outside']==1
    assert data['mean_abs_delta']==pytest.approx(.25)
    assert data['groups']['9']['rewards']==pytest.approx([.1,.75])
    assert 'never store' not in json.dumps(data)
    row=data['rows'][0]
    assert row['pieces']==['red','query','blue']
    assert data['zero_advantages']==0
    assert row['position']==1 and row['mask']==[True,False,True] and row['loss']==.5
    # Two action tokens contribute gaps 1 and 0. The environment token is excluded.
    assert row['sampler_gap']==pytest.approx(.5)
    assert client.get(path+'?step=3').json()['snapshot'] is None
    assert client.get(path+'?step=5').json()==result


def test_ngu_preserves_original_policy_versions():
    first, retry=experience(),experience()
    group_info([first], torch.tensor([.75]), 1)
    group_info([retry], torch.tensor([.75]), 3)
    combine_retries([first,retry])
    assert first.rollout_info['version']==1 and retry.rollout_info['version']==3
    assert first.rollout_info['rewards']==[.75,.75] and retry.rollout_info['position']==1


def test_retention_and_directory_guard(workspace, client):
    directory=workspace/'.runs'/'llm_2'
    job=trainer(directory)
    item=experience()
    for i in range(KEEP+3):
        job.step=i
        trace=Inspector(job)
        trace.observe(item,item,item.action_log_probs,torch.tensor(0.),1.,dict(index=1,prompt=[]))
        trace.save(job)
    assert snapshots(directory/'policy_steps')==list(range(KEEP+3,3,-1))
    other=workspace/'.runs'/'llm_3'
    other.mkdir()
    try:
        (other/'policy_steps').symlink_to(directory/'policy_steps',target_is_directory=True)
    except OSError:
        pytest.skip('Directory symlinks unavailable')
    assert client.get('/api/training/runs/llm_3/policy-steps').status_code==400


def test_advantage_only_replay_on_cpu(client):
    response=client.post('/api/training/playground',json=dict(advantages_only=True,
        methods=['grpo','dr_grpo','loo_grpo','rank_grpo'],rewards=[0,0,3],lengths=[1]*3))
    assert response.status_code==200,response.text
    results=response.json()
    assert all(set(row)=={'id','advantages'} for row in results)
    assert results[1]['advantages']==[-1,-1,2]
    assert results[2]['advantages']==[-1.5,-1.5,3.]
    assert results[3]['advantages']==[-.5,-.5,1.]


def test_recording_disabled_hides_observations_even_after_resume(tmp_path):
    job = trainer(tmp_path)
    job.config = {'policy_turns': 3, 'policy_record_observations': False}
    job.tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda ids: ['CALC', 'private', 'answer'])
    trace = Inspector(job)
    item = experience()
    item.rollout_info = dict(calls=[dict(tool='CALC', key='2+2', found=True, observation='private')])
    sidecar = dict(index=2, prompt=[dict(role='user', content='Task')])
    trace.observe(item, item, torch.zeros(1, 3), torch.tensor(1.), 1., sidecar)
    data = trace.report(job)
    assert 'private' not in json.dumps(data)
    assert data['rows'][0]['ids'] == [1, -1, 3]
    assert 'messages' not in data['groups']['9']
    assert item.rollout_info['calls'][0]['observation'] == 'private'
