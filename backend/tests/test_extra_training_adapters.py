import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from backend.routes.environments import DataRequest
from backend.services.environments import extra_rollouts as extra
from backend.services.environments.extra_profiles import options
from backend.services.environments.agent_data import prepare


def config(identifier='agentevolver',**kw):
 return DataRequest(**{**dict(mode='generate',generator='research',environment_profile=identifier,policy_model='local',limit=1,rollout_steps=2,validation_fraction=0),**kw}).model_dump()


def test_extra_profiles_validate_and_do_not_require_repository():
 for identifier in ('agentevolver','agentdojo','workarena'):
  c=config(identifier,target='vlm' if identifier=='workarena' else 'llm')
  assert c['collector_cwd']==''
 with pytest.raises(ValueError):options('agentevolver','{"service_url":"http://user:pass@host"}')
 with pytest.raises(ValueError):options('agentevolver','{"split":"test"}')
 with pytest.raises(ValueError):options('agentdojo','{"injection_task_id":"injection_task_0"}')


def fake_service(calls):
 def service(url,endpoint,**payload):
  calls.append((endpoint,payload))
  if endpoint=='get_env_profile':return {'success':True,'data':['task-1']}
  if endpoint=='create':return {'success':True,'data':{'state':[{'role':'system','content':'public tools'},{'role':'user','content':'public instruction'}],'info':{'reference':'SECRET'}}}
  if endpoint=='step':return {'success':True,'data':{'state':[{'role':'user','content':'public result'}],'is_terminated':True,'info':{'reference':'SECRET'}}}
  if endpoint=='evaluate':return {'success':True,'data':1.}
  return {'success':True}
 return service


def test_envservice_uses_evaluator_and_always_releases(tmp_path,monkeypatch):
 calls=[];monkeypatch.setattr(extra,'service',fake_service(calls))
 monkeypatch.setattr(extra,'policy',lambda *a,**kw:'print("work")')
 result=prepare(config(),tmp_path/'out',tmp_path/'metrics.json')
 assert result['counts']['train']==1
 assert [endpoint for endpoint,p in calls]==['get_env_profile','create','step','evaluate','release']
 ids=[p['instance_id'] for e,p in calls if 'instance_id' in p]
 assert len(set(ids))==1 and 'SECRET' not in (tmp_path/'out/rollouts.jsonl').read_text()


def test_envservice_releases_on_policy_error(tmp_path,monkeypatch):
 calls=[];monkeypatch.setattr(extra,'service',fake_service(calls))
 def fail(*a,**kw):raise ValueError('model offline')
 monkeypatch.setattr(extra,'policy',fail)
 with pytest.raises(ValueError,match='model offline'):prepare(config(),tmp_path/'out',tmp_path/'m.json')
 assert calls[-1][0]=='release'


def test_public_state_does_not_forward_metadata():
 assert extra.public_state([{'role':'tool','content':'visible','private':'SECRET'}])==[{'role':'user','content':'visible'}]
 with pytest.raises(ValueError):extra.public_state([{'role':'user','content':{'private':'SECRET'}}])


def test_workarena_retains_raw_visual_evaluation_and_closes(tmp_path,monkeypatch):
 from PIL import Image
 closed=[]
 class Task:
  @staticmethod
  def get_task_id():return 'workarena.test'
 class Env:
  def __init__(self,**kw):assert kw['headless']
  def reset(self,**kw):return {'goal':'public goal','screenshot':Image.new('RGB',(12,10)),'url':'https://example.test'},{}
  def step(self,action):return {},1.,True,False,{}
  def close(self):closed.append(True)
 class Actions:
  def __init__(self,**kw):assert kw['strict'] and not kw['multiaction']
  def describe(self):return 'click'
  def to_python_code(self,action):return action
 for name,value in {'browsergym':SimpleNamespace(),'browsergym.core':SimpleNamespace(),'browsergym.core.env':SimpleNamespace(BrowserEnv=Env),'browsergym.core.action':SimpleNamespace(),'browsergym.core.action.highlevel':SimpleNamespace(HighLevelActionSet=Actions),'browsergym.workarena':SimpleNamespace(ATOMIC_TASKS=[Task])}.items():monkeypatch.setitem(sys.modules,name,value)
 monkeypatch.setattr(extra,'policy',lambda *a,**kw:"send_msg_to_user('done')")
 result=prepare(config('workarena',target='vlm'),tmp_path/'out',tmp_path/'m.json')
 assert result['evaluation_only'] and result['raw_only'] and result['counts']['train']==0 and closed
 row=json.loads((tmp_path/'out/rollouts.jsonl').read_text())
 assert row['environment_metadata']['reward']==1
 assert (tmp_path/'out'/row['steps'][0]['image']).is_file()


def test_raw_research_preview_exposes_scores_without_training_handoff(client,tmp_path):
 from backend.routes import environments as routes
 run=tmp_path/'.runs/agentdata_eval';run.mkdir(parents=True)
 (run/'config.json').write_text(json.dumps({'stage':'environment_data','generator':'research'}))
 folder=tmp_path/'datasets/agent-data/agentdata_eval';folder.mkdir(parents=True)
 row={'messages':[{'role':'user','content':'task'}],'environment_metadata':{'reward':0}}
 (folder/'rollouts.jsonl').write_text(json.dumps(row)+'\n')
 response=client.get('/api/environments/data/jobs/agentdata_eval/rollouts')
 assert response.status_code==200 and response.json()['rows'][0]['record']==row
