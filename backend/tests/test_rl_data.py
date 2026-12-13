import io,json
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare,normalize
from backend.services.environments.data_catalog import dataset
from backend.services.environments.json_array import objects
from backend.services.environments.rl_catalog import SOURCES
from backend.services.environments.rl_verify import score,arithmetic


def config(identifier='rl-gsm8k',**kwargs):return DataRequest(mode='hub',dataset_id=identifier,validation_fraction=0,**kwargs).model_dump()

def task(reference='42',verifier='final_answer',**kwargs):return {'task_spec':{'reference':reference,'verifier':verifier,**kwargs}}


def test_catalog_training_only_and_explicit_runtime_capabilities(client):
    cards=[s for s in client.get('/api/environments/data/catalog').json()['datasets'] if s.get('rl_source')]
    assert len(cards)==49 and len({s['id'] for s in cards})==49
    assert all(s['split']=='train' and s['target']=='tasks' and not s['has_traces'] for s in cards)
    assert dataset('rl-bigmath')['requires_access']
    assert not dataset('rl-intellect3-code')['native_verifier']
    assert not dataset('rl-agentgym-alfworld')['native_candidates']


@pytest.mark.parametrize('reply,reference,expected',[('<answer>0.5</answer>','\\frac{1}{2}',1),('Reasoning 42 but <answer>41</answer>','42',0),('Answer: 42','42',1),('\\boxed{42}','42',1),('{"answer":"yes"}','yes',1),('1 2','12',0),('__import__("os").system("id")','1',0),('1/0','1',0)])
def test_answer_checks_are_bounded_and_do_not_execute(reply,reference,expected):
    reward,method=score(task(reference),reply);assert reward==expected


def test_countdown_checks_operands_not_only_target():
    t=task(10,'countdown',nums=[2,3,4],target=10)
    assert score(t,'<answer>2*3+4</answer>')[0]==1
    assert score(t,'<answer>10</answer>')[0]==0
    assert score(t,'<answer>2+3+4+1</answer>')[0]==0
    assert score(t,'<answer>2**3+2</answer>')[0]==0
    assert score(task(None,'external'),'correct-looking code')[0] is None


def test_json_arrays_stream_without_reading_entire_file_and_reject_bad_records():
    class Tiny(io.StringIO):
        def read(self,n=-1):assert n>0;return super().read(min(n,11))
    source='[{"item_id":"one"},{"item_id":"two"}]'
    assert list(objects(Tiny(source)))==[{'item_id':'one'},{'item_id':'two'}]
    for data in ['{}','[{"x":1},]','[1]','[{"x":1}']:
        with pytest.raises(ValueError):list(objects(Tiny(data)))


def test_task_pool_keeps_reference_private_and_never_fakes_an_assistant(tmp_path):
    result=prepare(config(),tmp_path/'pool',tmp_path/'metrics.json',rows=[{'question':'Compute a sum','answer':'hidden reasoning #### 987654321'}])
    row=json.loads(Path(result['train_path']).read_text())
    assert result['target']=='tasks' and result['task_capabilities']['native_verified']
    assert row['task_spec']['reference']=='987654321' and '987654321' not in row['prompt']
    assert all(m['role']!='assistant' for m in row['messages']) and 'response' not in row


def test_calendar_history_is_context_not_target(tmp_path):
    source=dataset('rl-nemotron-calendar')
    result=normalize({'responses_create_params':{'input':[{'role':'user','content':'earlier question'},{'role':'assistant','content':'earlier response'},{'role':'user','content':'next question'}]},'exp_cal_state':{'secret':'state'}},'rl_tasks',{'_source':source})[0]
    assert 'earlier response' in result['prompt'] and 'secret' not in result['prompt']
    assert 'response' not in result and not result['task_metadata']['native_verifier']


def test_visual_tasks_materialize_an_owned_image(tmp_path):
    result=prepare(config('rl-geometry3k'),tmp_path/'pool',tmp_path/'metrics.json',rows=[{'problem':'Find x','answer':'3','images':[Image.new('RGB',(30,30),'red')]}])
    row=json.loads(Path(result['train_path']).read_text())
    assert result['task_capabilities']['modalities']==['vlm'] and Path(row['image']).is_file()
    assert 'images' not in row['task_spec']['source_record']


def test_task_ids_do_not_pretend_to_have_initial_observations(tmp_path):
    result=prepare(config('rl-agentgym-alfworld'),tmp_path/'pool',tmp_path/'metrics.json',rows=[{'item_id':'env-task-1'}])
    assert not result['task_capabilities']['native_candidates']
    row=json.loads(Path(result['train_path']).read_text());assert row['task_spec']['task_index']=='env-task-1'


def generation(tmp_path,**kwargs):
    pool=prepare(config(),tmp_path/'pool',tmp_path/'pool-metrics.json',rows=[{'question':'Return the secret integer','answer':'#### 987654321'}])
    c=DataRequest(mode='generate',generator='rl-tasks',task_source_run='pool-id',policy_model='fixture',limit=1,rl_candidates_per_task=2,validation_fraction=0,**kwargs).model_dump();c['task_source_file']=pool['train_path']
    return c


def test_model_generation_keeps_all_raw_scores_and_only_selected_sft_targets(tmp_path,monkeypatch):
    from backend.services.environments import rl_rollouts
    answers=iter(['<answer>1</answer>','<answer>987654321</answer>'])
    def policy(c,messages,image,**kw):
        assert '987654321' not in json.dumps(messages)
        assert kw['temperature']==.7
        return next(answers)
    monkeypatch.setattr(rl_rollouts,'policy',policy)
    c=generation(tmp_path);result=prepare(c,tmp_path/'generated',tmp_path/'metrics.json')
    assert result['counts']['train']==1
    raw=[json.loads(line) for line in Path(result['rollouts_path']).read_text().splitlines()]
    assert [r['environment_metadata']['reward'] for r in raw]==[0,1]
    assert all(not r['environment_metadata']['environment_executed'] for r in raw)


def test_unscored_mode_does_not_invent_a_code_execution_reward(tmp_path,monkeypatch):
    from backend.services.environments import rl_rollouts
    pool=prepare(config('rl-apps'),tmp_path/'pool',tmp_path/'pool-metrics.json',rows=[{'question':'Implement add','input_output':'{"inputs":["1 2"],"outputs":["3"]}'}])
    c=DataRequest(mode='generate',generator='rl-tasks',task_source_run='pool',policy_model='fixture',rl_generation_mode='candidates',keep_winners_only=False,limit=1,rl_candidates_per_task=1,validation_fraction=0).model_dump();c['task_source_file']=pool['train_path']
    monkeypatch.setattr(rl_rollouts,'policy',lambda *a,**kw:'print(3)')
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['preview'][0]['trace_metadata']['reward'] is None
    assert result['counts']['train']==1


def test_native_generation_rejects_a_pool_without_a_native_verifier_before_launch(client,workspace):
    root=workspace;run='agentdata_pool';folder=root/'datasets/agent-data'/run;meta=root/'.runs'/run;meta.mkdir(parents=True);folder.mkdir(parents=True)
    (meta/'config.json').write_text(json.dumps({'stage':'environment_data'}));(meta/'metrics.json').write_text('{"status":"completed"}')
    (folder/'train.jsonl').write_text('{}\n');(folder/'result.json').write_text(json.dumps({'target':'tasks','train_path':str(folder/'train.jsonl'),'task_capabilities':{'native_candidates':True,'native_verified':False,'modalities':['llm']}}))
    response=client.post('/api/environments/data/jobs',json={'mode':'generate','generator':'rl-tasks','task_source_run':run,'policy_model':'local','limit':1})
    assert response.status_code==400 and 'external verifier' in response.text


def test_rl_request_budget():
    with pytest.raises(ValueError,match='1,000'):
        DataRequest(mode='generate',generator='rl-tasks',task_source_run='pool',policy_model='local',limit=200,rl_candidates_per_task=8)



def test_all_failed_candidates_are_a_successful_raw_only_collection(tmp_path,monkeypatch):
    from backend.services.environments import rl_rollouts
    monkeypatch.setattr(rl_rollouts,'policy',lambda *a,**kw:'<answer>wrong</answer>')
    result=prepare(generation(tmp_path),tmp_path/'out',tmp_path/'metrics.json')
    assert result['raw_only'] and result['counts']=={'train':0,'validation':0}
    assert len(Path(result['rollouts_path']).read_text().splitlines())==2


def test_raw_candidate_api_preserves_null_reward_and_rejects_other_jobs(client,workspace):
    folder=workspace/'datasets/agent-data/agentdata_raw';folder.mkdir(parents=True);run=workspace/'.runs/agentdata_raw';run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps({'stage':'environment_data','generator':'rl-tasks'}));(run/'metrics.json').write_text('{"status":"completed"}')
    (folder/'rollouts.jsonl').write_text(json.dumps({'messages':[{'role':'assistant','content':'candidate'}],'environment_metadata':{'reward':None,'reward_method':'external_verifier_required','model':'fixture'}})+'\n')
    response=client.get('/api/environments/data/jobs/agentdata_raw/rollouts')
    assert response.status_code==200 and response.json()['rows'][0]['record']['environment_metadata']['reward'] is None
    assert client.get('/api/environments/data/jobs/agentdata_raw/rollouts?limit=100').status_code==400


def test_visual_pool_merge_copies_images_and_retains_capabilities(tmp_path):
    from backend.services.environments.library import merge
    root=tmp_path/'workspace';ids=['agentdata_a','agentdata_b']
    for index,run in enumerate(ids):
        folder=root/'datasets/agent-data'/run;meta=root/'.runs'/run;meta.mkdir(parents=True)
        (meta/'config.json').write_text('{"stage":"environment_data"}');(meta/'metrics.json').write_text('{"status":"completed"}')
        result=prepare(config('rl-geometry3k'),folder,meta/'prepare.json',rows=[{'problem':'Find x '+str(index),'answer':str(index),'images':[Image.new('RGB',(20,20),(index,0,0))]}])
        (folder/'result.json').write_text(json.dumps(result))
    out=root/'datasets/agent-data/agentdata_merge'
    result=merge({'workspace_root':str(root),'source_runs':ids,'split_policy':'preserve','validation_fraction':0,'seed':42,'max_export_mb':16},out,tmp_path/'metrics.json')
    assert result['task_capabilities']=={'native_candidates':True,'native_verified':True,'modalities':['vlm']}
    rows=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    assert all(Path(row['image']).is_relative_to(out) for row in rows)


def test_archive_members_are_never_extracted(tmp_path):
    import tarfile
    from backend.services.environments.rl_tasks import bundle_instruction
    raw=io.BytesIO()
    with tarfile.open(fileobj=raw,mode='w:gz') as archive:
        member=tarfile.TarInfo('../instruction.md');payload=b'bad';member.size=len(payload);archive.addfile(member,io.BytesIO(payload))
    with pytest.raises(ValueError,match='Unsafe'):bundle_instruction(raw.getvalue())
    assert not (tmp_path/'instruction.md').exists()


def test_collection_stops_when_cancelled_before_model_request(tmp_path,monkeypatch):
    from backend.services.environments import rl_rollouts
    def fail(*a,**kw):raise AssertionError('Policy should not be called')
    monkeypatch.setattr(rl_rollouts,'policy',fail)
    c=generation(tmp_path);result=prepare(c,tmp_path/'out',tmp_path/'metrics.json',cancelled=lambda:True)
    assert result['stopped'] and result['counts']['train']==0



def test_same_visual_question_on_different_images_has_distinct_task_ids():
    source=dataset('rl-geometry3k')
    one=normalize({'problem':'Find x','answer':'3','images':[Image.new('RGB',(10,10),'red')]},'rl_tasks',{'_source':source})[0]
    two=normalize({'problem':'Find x','answer':'4','images':[Image.new('RGB',(10,10),'blue')]},'rl_tasks',{'_source':source})[0]
    assert one['task_id']!=two['task_id']
