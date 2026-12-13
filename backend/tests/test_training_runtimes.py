"""Boundary tests for live training adapters; fake SDK tests are not live validation."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from backend.routes.environments import DataRequest,research_python
from backend.services.environments.agent_data import prepare
from backend.services.environments import training_runtime as runtime
from backend.services.environments import research_rollouts as sdk
from backend.services.environments import harbor_training as harbor
from backend.services.environments.training_profiles import PACKS


def config(**patch):
    values=dict(mode='generate',generator='research',environment_profile='gem',policy_model='local',limit=2,rollout_steps=4,validation_fraction=0)
    return DataRequest(**{**values,**patch}).model_dump()


@pytest.mark.parametrize('identifier,opts',[
    ('gem',{'env_id':'code:Taco8k'}),('gem',{'env_id':None}),
    ('smoldata',{'split':'test'}),('termgrade',{'split':'heldout120'}),
    ('automation-envs',{'split':'test_automation_unvalidated'}),('programgym',{'split':'test'}),
    ('harbor-local',{'unknown':True}),
])
def test_reject_unsupported_wrappers_and_heldout_splits(identifier,opts):
    with pytest.raises(ValueError):config(environment_profile=identifier,research_options=json.dumps(opts))


def test_task_download_profiles_do_not_require_upstream_checkout():
    for identifier in PACKS:assert config(environment_profile=identifier)['collector_cwd']==''


def test_gem_does_not_expose_private_info_and_keeps_failed_raw(tmp_path,monkeypatch):
    seen=[];closed=[]
    class Env:
        def reset(self,seed):return 'public task',{'answer':'SECRET'}
        def step(self,action):return 'public feedback',0.,True,False,{'answer':'SECRET'}
        def close(self):closed.append(True)
    monkeypatch.setitem(sys.modules,'gem',SimpleNamespace(make=lambda name:Env()))
    monkeypatch.setitem(sys.modules,'gem.envs',SimpleNamespace())
    monkeypatch.setattr(runtime,'version',lambda _: 'test-version')
    def policy(c,messages,**kwargs):seen.append(json.dumps(messages));return 'wrong action'
    monkeypatch.setattr(sdk,'policy',policy)
    result=prepare(config(),tmp_path/'out',tmp_path/'metrics.json')
    assert result['raw_only'] and result['counts']['train']==0 and closed
    raw=(tmp_path/'out/rollouts.jsonl').read_text()
    assert len(raw.splitlines())==2 and 'SECRET' not in raw and all('SECRET' not in value for value in seen)


def test_gem_truncated_reward_is_not_success(tmp_path,monkeypatch):
    class Env:
        def reset(self,seed):return 'public',{}
        def step(self,action):return 'feedback',1.,False,True,{}
    monkeypatch.setitem(sys.modules,'gem',SimpleNamespace(make=lambda name:Env()))
    monkeypatch.setitem(sys.modules,'gem.envs',SimpleNamespace())
    monkeypatch.setattr(runtime,'version',lambda _: 'test')
    monkeypatch.setattr(sdk,'policy',lambda *a,**kw:'action')
    result=prepare(config(),tmp_path/'out',tmp_path/'m.json')
    assert result['raw_only']
    raw=json.loads((tmp_path/'out/rollouts.jsonl').read_text().splitlines()[0])
    assert raw['environment_metadata']['truncated']


def test_termgrade_manifest_selects_only_verified_train(tmp_path):
    manifest=tmp_path/'tasks.jsonl'
    rows=[{'task':'train','split':'train151','oracle_verified':True,'gradable':True},
          {'task':'holdout','split':'heldout120','oracle_verified':True,'gradable':True},
          {'task':'bad','split':'train151','oracle_verified':False,'gradable':True}]
    manifest.write_text('\n'.join(json.dumps(r) for r in rows))
    selected,split=harbor.selected(config(environment_profile='termgrade'),None,'sha',lambda name:manifest)
    assert selected==[{'path':'environments/train','group':'train'}] and split=='train151'


def test_automation_manifest_excludes_disallowed_rows_and_retains_groups(tmp_path):
    manifest=tmp_path/'train.jsonl'
    rows=[{'task_id':'ok','task_path':'tasks/ok','source_group':'workbook-1'},
          {'task_id':'no','task_path':'tasks/no','exclude_from_training':True},
          {'task_id':'bad','task_path':'tasks/bad','quality_good':False}]
    manifest.write_text('\n'.join(json.dumps(r) for r in rows))
    selected,_=harbor.selected(config(environment_profile='automation-envs'),None,'sha',lambda name:manifest)
    assert selected==[{'path':'tasks/ok','group':'workbook-1'}]


@pytest.mark.parametrize('path',['../escape','tasks/../../escape','/tmp/task','tasks\\escape','./task'])
def test_download_paths_cannot_escape_cache(path):
    with pytest.raises(ValueError):harbor.relative(path)


def test_invalid_reward_is_not_a_pass():
    assert harbor.reward(SimpleNamespace(reward_valid=False,verifier_result=SimpleNamespace(rewards={'reward':1}))) is None
    assert harbor.reward(SimpleNamespace(reward_valid=True,verifier_result=SimpleNamespace(rewards={'reward':0})))==0
    with pytest.raises(ValueError):harbor.reward(SimpleNamespace(reward_valid=True,verifier_result=SimpleNamespace(rewards={'a':1,'b':0})))
    with pytest.raises(ValueError):harbor.reward(SimpleNamespace(reward_valid=True,verifier_result=SimpleNamespace(rewards={'reward':float('nan')})))


def test_legacy_runtime_does_not_override_shared_python_but_explicit_python_wins(tmp_path,monkeypatch):
    from backend.routes import environments as routes
    monkeypatch.setattr(routes,'PROJECT_ROOT',tmp_path)
    folder=tmp_path/'environment-runtimes/gem';(folder/'bin').mkdir(parents=True)
    (folder/'bin/python').touch();(folder/'ready.json').write_text('{}')
    assert research_python('','gem')==sys.executable
    assert research_python(sys.executable,'gem')==str(Path(sys.executable).resolve())


def test_runtime_api_rejects_unlisted_package_and_uses_owned_paths(client,tmp_path,monkeypatch):
    from backend.routes import environments as routes
    monkeypatch.setattr(routes,'PROJECT_ROOT',tmp_path)
    launches=[];monkeypatch.setattr(routes.processes,'launch',lambda *args,**kwargs:launches.append((args,kwargs)))
    response=client.get('/api/environments/data/training/runtime/gem')
    assert response.status_code==200 and not response.json()['ready']
    assert client.post('/api/environments/data/training/runtime/gem/install').status_code==200
    assert 'training_setup_worker.py' in launches[0][0][1][1]
    assert client.post('/api/environments/data/training/runtime/arbitrary/install').status_code==422
