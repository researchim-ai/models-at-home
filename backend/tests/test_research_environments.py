"""Contract/regression tests; fake SDKs are not presented as live upstream validation."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from PIL import Image
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare
from backend.services.environments import research_rollouts as sdk
from backend.services.environments.research_profiles import PROFILES
from backend.services.environments.research_runtime import options


def config(**kw):
    return DataRequest(mode='generate',generator='research',environment_profile='appworld',policy_model='local-policy',
                       limit=2,validation_fraction=0,**kw).model_dump()


def test_eight_profiles_keep_their_capabilities_and_setup_in_catalog(client):
    response=client.get('/api/environments/data/catalog');assert response.status_code==200
    cards={p['id']:p for p in response.json()['frameworks']}
    assert {'gem','smoldata','termgrade','programgym','automation-envs','harbor-local'} <= {p['id'] for p in PROFILES}
    for p in PROFILES:
        card=cards[p['id']]
        assert card['research_profile'] and card['import_format']=='research'
        assert card['setup_note']==p['setup_note'] and card['runner']==p['runner']
        assert not card['collector_bridge']
    assert cards['bird-interact']['runner']=='collector'
    assert cards['osworld']['target']=='vlm'


@pytest.mark.parametrize('patch,message',[
    ({'environment_profile':'made-up'},'Unknown research'),
    ({'research_options':'{"split":"test_challenge"}'},'train/dev'),
    ({'research_options':'{"arbitrary_module":"os"}'},'Unknown options'),
    ({'policy_url':'https://token:secret@example.com/v1'},'credentials'),
    ({'target':'vlm'},'exports llm'),
    ({'limit':100,'rollout_steps':64},'1,000'),
    ({'task_source_run':'tasks1'},'own task selection'),
])
def test_invalid_research_requests_fail_before_launch(patch,message):
    values={'mode':'generate','generator':'research','environment_profile':'appworld','policy_model':'local','limit':2}
    with pytest.raises(ValueError,match=message):DataRequest(**{**values,**patch})


def test_envscaler_requires_real_assets_and_rejects_boolean_worker_count():
    with pytest.raises(ValueError,match='JSON assets'):
        DataRequest(mode='generate',generator='research',environment_profile='envscaler',collector_cwd='/repo',policy_model='local')
    with pytest.raises(ValueError,match='integer'):
        options('agent-world','{"workers":true}')


def test_dependency_probe_reports_missing_runtime_and_blocks_launch(client,tmp_path):
    request={'environment_profile':'osworld','collector_cwd':str(tmp_path),'research_options':'{}'}
    probe=client.post('/api/environments/data/research/probe',json=request)
    assert probe.status_code==200
    body=probe.json();assert not body['dependencies_ready'] and not body['live_verified']
    assert any(not check['ready'] for check in body['checks'])
    response=client.post('/api/environments/data/jobs',json={**request,'mode':'generate','generator':'research','policy_model':'local','target':'vlm','limit':1})
    assert response.status_code==400 and 'dependencies' in response.text
    assert not list((tmp_path/'.runs').glob('agentdata_*'))


def test_reference_synthesis_uses_actual_released_filename_and_owned_output(tmp_path):
    from backend.services.environments.research import command
    (tmp_path/'graph_syth.py').touch()
    c=config();c.update(environment_profile='agent-world',collector_cwd=str(tmp_path),research_options='{}')
    argv,export=command(c)
    assert argv[1]==str(tmp_path/'graph_syth.py') and '{output_dir}/references.json' in argv
    assert '--workers' in argv and argv[argv.index('--workers')+1]=='1'
    assert export=='references.json'


def test_browser_command_limits_selected_tasks_instead_of_running_whole_benchmark(tmp_path):
    from backend.services.environments.research_browser import selected_tasks
    (tmp_path/'evaluation').mkdir();(tmp_path/'evaluation/run_eval_parallel.py').touch()
    folder=tmp_path/'apps/gmail';folder.mkdir(parents=True)
    (folder/'real-tasks.json').write_text(json.dumps([{'id':str(i),'difficulty':'easy','instruction':'Do task','verify':'verify.py'} for i in range(20)]))
    c=config();c.update(environment_profile='webarena-infinity',collector_cwd=str(tmp_path),research_options='{}',source_offset=3,limit=2)
    _,tasks=selected_tasks(c,options('webarena-infinity','{}'))
    assert [task['id'] for task in tasks]==['3','4']


def test_appworld_uses_evaluator_not_self_report_and_always_closes(tmp_path,monkeypatch):
    worlds=[]
    class World:
        def __init__(self,**kw):
            self.task=SimpleNamespace(supervisor={'email':'user@example.test'},app_descriptions={'mail':'Mail'},instruction='Send mail')
            self.closed=False;worlds.append(self)
        def evaluate(self):return SimpleNamespace(success=False)
        def close(self):self.closed=True
    monkeypatch.setitem(sys.modules,'appworld',SimpleNamespace(AppWorld=World,load_task_ids=lambda split:['task-1','task-2']))
    monkeypatch.setattr(sdk,'policy',lambda *args:'{"done":true}')
    c=config()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['raw_only'] and result['counts']['train']==0
    assert all(w.closed for w in worlds)
    raw=[json.loads(line) for line in (tmp_path/'out/rollouts.jsonl').read_text().splitlines()]
    assert len(raw)==2 and all(r['environment_metadata']['reward']==0 for r in raw)


def test_appworld_collects_code_and_exports_successful_task_groups(tmp_path,monkeypatch):
    worlds=[]
    class World:
        def __init__(self,**kw):
            self.task=SimpleNamespace(supervisor={},app_descriptions={},instruction='Send mail '+kw['task_id']);self.closed=False;worlds.append(self)
        def execute(self,code):assert code=='print(1)';return 'sent'
        def task_completed(self):return True
        def evaluate(self):return SimpleNamespace(success=True)
        def close(self):self.closed=True
    monkeypatch.setitem(sys.modules,'appworld',SimpleNamespace(AppWorld=World,load_task_ids=lambda split:['task-1','task-2']))
    monkeypatch.setattr(sdk,'policy',lambda *args:'{"code":"print(1)"}')
    result=prepare(config(),tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==2 and result['source']['id']=='appworld'
    assert all(w.closed for w in worlds)
    assert all(row['environment_metadata']['verification_scope']=='episode_final_state' for row in result['preview'])


def test_envscaler_does_not_expose_hidden_checklist_to_policy(tmp_path,monkeypatch):
    class Env:
        task_items=[{},{}]
        task_id='public-task'
        def __init__(self,**kw):self.closed=False
        def reset(self,**kw):return 'Visible instruction',{'env_introduction':'Visible rules','tools':[{'name':'add'}],'task':{'checklist':'SECRET_CHECK'}}
        def step(self,action):
            assert action['tool_calls'][0]['function']['name']=='chat_with_user'
            return 'done',1,True,False,{'hidden':'SECRET_CHECK'}
        def close(self):self.closed=True
    monkeypatch.setitem(sys.modules,'envscaler_env',SimpleNamespace(EnvScalerNonConvRLEnv=Env))
    def policy(c,messages,*args):
        assert 'SECRET_CHECK' not in json.dumps(messages)
        return '{"name":"chat_with_user","arguments":{"content":"Task Completed"}}'
    monkeypatch.setattr(sdk,'policy',policy)
    c=config();c.update(environment_profile='envscaler',research_options='{"mode":"train","env_items_path":"/env.json","task_items_path":"/tasks.json"}')
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==2
    rows=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    assert rows[0]['source_group']==rows[1]['source_group']
    assert result['preview'][0]['environment_metadata']['reward']==1


def test_osworld_exports_current_screenshot_at_original_coordinate_resolution(tmp_path,monkeypatch):
    buffer=io.BytesIO();Image.new('RGB',(1600,900),'red').save(buffer,format='PNG')
    closed=[]
    class Env:
        def __init__(self,**kw):assert kw['action_space']=='pyautogui'
        def reset(self,**kw):return {'screenshot':buffer.getvalue()}
        def step(self,code):assert code=='DONE';return {},0,True,{}
        def evaluate(self):return .75
        def close(self):closed.append(True)
    monkeypatch.setitem(sys.modules,'desktop_env',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'desktop_env.desktop_env',SimpleNamespace(DesktopEnv=Env))
    def policy(c,messages,image):
        assert image.size==(1600,900) and '1600x900' in messages[-1]['content']
        return '{"done":true}'
    monkeypatch.setattr(sdk,'policy',policy)
    task=tmp_path/'task.json';task.write_text(json.dumps({'id':'custom1','instruction':'Close window','split':'train'}))
    c=config();c.update(environment_profile='osworld',target='vlm',keep_winners_only=False,research_options=json.dumps({'task_file':str(task),'path_to_vm':str(tmp_path)}))
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['target']=='vlm' and closed
    row=json.loads(Path(result['train_path']).read_text())
    assert Image.open(row['image']).size==(1600,900) and row['environment_metadata']['reward']==.75
    assert row['environment_metadata']['source_split']=='train'
    from homellm.training.vlm_data import VLMJsonlDataset
    data=VLMJsonlDataset(result['train_path']);assert data[0]['target_text']=='{"done":true}'


def test_sdk_closes_environment_when_policy_raises(tmp_path,monkeypatch):
    closed=[]
    class Env:
        def __init__(self,**kw):pass
        def reset(self,**kw):return {'screenshot':Image.new('RGB',(32,32))}
        def close(self):closed.append(True)
    monkeypatch.setitem(sys.modules,'desktop_env',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'desktop_env.desktop_env',SimpleNamespace(DesktopEnv=Env))
    def policy(*_):raise ValueError('policy unavailable')
    monkeypatch.setattr(sdk,'policy',policy)
    task=tmp_path/'task.json';task.write_text(json.dumps({'id':'custom','instruction':'x'}))
    c=config();c.update(environment_profile='osworld',target='vlm',research_options=json.dumps({'task_file':str(task),'path_to_vm':str(tmp_path)}))
    with pytest.raises(ValueError,match='policy unavailable'):prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert closed==[True]


def test_agent_world_reference_chains_are_labelled_without_inventing_reward(tmp_path):
    source=tmp_path/'references.json'
    source.write_text(json.dumps([{'env_id':'env1','question':'Find balance','final_answer':'10','rubrics':{'checks':['balance']},'tool_chain':[{'tool':'balance','arguments':{},'observation':{'balance':10}}]}]))
    c=DataRequest(mode='import',import_format='research',environment_profile='agent-world',local_path=str(source),validation_fraction=0).model_dump()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==2
    row=result['preview'][-1]
    assert row['environment_metadata']['reward'] is None
    assert row['environment_metadata']['verification_scope']=='upstream_reference_chain_replay'
    assert 'balance' in row['prompt']


def test_visual_research_import_preserves_episode_group_and_step_alignment(tmp_path):
    for i in range(2):Image.new('RGB',(1200,700),(i,0,0)).save(tmp_path/f'{i}.png')
    source=tmp_path/'traces.jsonl'
    source.write_text(json.dumps({'task_id':'one-task','instruction':'Click then type','steps':[
        {'observation':'Before click','action':{'click':[100,100]},'image':'0.png'},
        {'observation':'After click','action':{'text':'hello'},'image':'1.png'}]})+'\n')
    c=DataRequest(mode='import',import_format='research',target='vlm',local_path=str(source),validation_fraction=0).model_dump()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    rows=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    assert len(rows)==2 and rows[0]['source_group']==rows[1]['source_group']
    assert rows[0]['image']!=rows[1]['image'] and Image.open(rows[1]['image']).size==(1200,700)
    assert 'Before click' in rows[1]['prompt'] and 'After click' in rows[1]['prompt']


def test_browser_import_rejects_unreliable_screenshot_history_alignment(tmp_path):
    folder=tmp_path/'browser';folder.mkdir();(folder/'screenshots').mkdir()
    (folder/'result.json').write_text(json.dumps({'task_id':'t','instruction':'Navigate','passed':True,'is_done':True}))
    (folder/'history.json').write_text(json.dumps([{'thought':'click','actions':[{'type':'click','x':1,'y':2}]}]))
    for i in range(2):Image.new('RGB',(10,10)).save(folder/'screenshots'/f'step_{i}.png')
    c=DataRequest(mode='import',import_format='research',target='vlm',local_path=str(folder),validation_fraction=0).model_dump()
    with pytest.raises(ValueError,match='counts differ'):prepare(c,tmp_path/'out',tmp_path/'metrics.json')


def test_research_import_rejects_screenshot_path_escape(tmp_path):
    source=tmp_path/'source';source.mkdir();Image.new('RGB',(10,10)).save(tmp_path/'outside.png')
    (source/'traces.jsonl').write_text(json.dumps({'task_id':'t','instruction':'Click','steps':[{'observation':'x','action':'click','image':'../outside.png'}]})+'\n')
    c=DataRequest(mode='import',import_format='research',target='vlm',local_path=str(source/'traces.jsonl'),validation_fraction=0).model_dump()
    with pytest.raises(ValueError,match='inside the export'):prepare(c,tmp_path/'out',tmp_path/'metrics.json')


def test_managed_bird_collector_runs_imports_and_preserves_reward(tmp_path):
    script=tmp_path/'collect.py'
    script.write_text('import sys,json\nfrom pathlib import Path\nout=Path(sys.argv[1])\n(out/"traces.jsonl").write_text(json.dumps({"task_id":"sql1","reward":0.5,"terminated":True,"messages":[{"role":"user","content":"Find user"},{"role":"assistant","content":"SELECT name FROM users"}]})+"\\n")\n')
    c=DataRequest(mode='generate',generator='research',environment_profile='bird-interact',collector_cwd=str(tmp_path),collector_argv=json.dumps([sys.executable,str(script),'{output_dir}']),keep_winners_only=False,validation_fraction=0,limit=1).model_dump()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==1 and result['source']['runner']=='collector'
    assert result['preview'][0]['environment_metadata']['reward']==.5



def test_androidworld_evaluates_parameterized_tasks_without_rerunning_emulator_setup(tmp_path,monkeypatch):
    import numpy as np
    events=[]
    class Env:
        def reset(self,**kw):events.append('reset')
        def get_state(self,**kw):return SimpleNamespace(pixels=np.zeros((64,80,3),dtype=np.uint8))
        def close(self):events.append('close')
    env=Env();parameters=iter([{'case':0},{'case':1}])
    class Task:
        goal='Complete mobile task'
        def __init__(self,params):self.params=params
        @staticmethod
        def generate_random_params():return next(parameters)
        def initialize_task(self,env):events.append('initialize')
        def is_successful(self,env):events.append('evaluate');return self.params['case']
        def tear_down(self,env):events.append('teardown')
    class Registry:
        ANDROID_WORLD_FAMILY='android'
        def get_registry(self,family):return {'ContactsAddContact':Task}
    def launch(**kw):
        assert kw['emulator_setup'] is False
        return env
    monkeypatch.setitem(sys.modules,'android_world',SimpleNamespace(registry=SimpleNamespace(TaskRegistry=Registry)))
    monkeypatch.setitem(sys.modules,'android_world.env',SimpleNamespace(env_launcher=SimpleNamespace(load_and_setup_env=launch)))
    monkeypatch.setitem(sys.modules,'android_world.env.json_action',SimpleNamespace(JSONAction=lambda **kw:SimpleNamespace(**kw)))
    monkeypatch.setattr(sdk,'policy',lambda *args:'{"action_type":"status","goal_status":"complete"}')
    c=config();c.update(environment_profile='androidworld',target='vlm',research_options='{}')
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==1
    raw=[json.loads(line) for line in Path(result['rollouts_path']).read_text().splitlines()]
    assert [row['environment_metadata']['reward'] for row in raw]==[0,1]
    assert raw[0]['task_id']!=raw[1]['task_id']
    assert events.count('evaluate')==2 and events.count('teardown')==2 and events[-1]=='close'
    assert raw[1]['steps'][0]['image'].startswith('screenshots/')


def test_sdk_raw_visual_export_can_be_reimported(tmp_path):
    folder=tmp_path/'export';folder.mkdir();(folder/'screenshots').mkdir()
    Image.new('RGB',(1200,700),'blue').save(folder/'screenshots/0_0.png')
    item=sdk.example([{'role':'user','content':'Click blue'}],'{"done":true}',folder/'screenshots/0_0.png')
    c=config();c.update(environment_profile='osworld',target='vlm')
    raw=sdk.finish(c,'task1',0,[{'role':'system','content':'Control desktop'},{'role':'user','content':'Click blue'}],[item],1,True)
    raw.pop('_prepared_examples')
    (folder/'rollouts.jsonl').write_text(json.dumps(raw)+'\n')
    request=DataRequest(mode='import',target='vlm',import_format='research',environment_profile='osworld',local_path=str(folder/'rollouts.jsonl'),validation_fraction=0).model_dump()
    result=prepare(request,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==1
    assert result['preview'][0]['environment_metadata']['reward']==1
