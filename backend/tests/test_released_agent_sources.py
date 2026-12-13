import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from backend.routes.environments import DataRequest
from backend.paths import atomic_json
from backend.services.environments.agent_data import normalize,prepare
from backend.services.environments.library import merge
from backend.services.environments.hub_stream import manifest_files


def task(name='t1',check='pytest'):
    return {'prompt':[{'role':'user','content':'Solve task '+name}],'data_source':'opensource-code','reward_model':{'style':'rule','ground_truth':''},'extra_info':{'instance_id':name,'instance_json':json.dumps({'docker_image':'source-image:tag','test_command':check})}}


def test_mimo_tasks_preserve_verifier_specs_without_fabricating_completions(tmp_path):
    row=task(check='do-not-execute-this')
    c=DataRequest(dataset_id='mimo-rl-code',validation_fraction=0).model_dump()
    result=prepare(c,tmp_path/'data',tmp_path/'metrics.json',rows=[row],revision='checked-sha')
    record=json.loads(Path(result['train_path']).read_text())
    assert result['target']=='tasks' and record['task_spec']==row
    assert 'response' not in record and all(message['role']!='assistant' for message in record['messages'])
    assert record['task_metadata']['domain']=='code' and not record['task_metadata']['assets_downloaded']
    assert record['task_id']=='MiMo:code:t1'
    with pytest.raises(ValueError,match='without assistant'):normalize({**row,'prompt':[{'role':'assistant','content':'not a task'}]},'mimo_tasks',c)


def researcher(chunk=0):
    return {'qid':0,'chunk_idx':chunk,'num_chunks':2,'status':'success','answer':'source reference','messages':[{'role':'developer','content':[{'text':'Use the browser','tools':None}]},{'role':'user','content':[{'text':'Question'}]},{'role':'assistant','channel':'analysis','content':[{'text':'Consider evidence'}]},{'role':'assistant','channel':'analysis','recipient':'browser.search','content':[{'text':'{"query":"evidence"}'}]},{'role':'tool','name':'browser.search','content':[{'text':'Observed evidence'}]},{'role':'assistant','channel':'final','content':[{'text':'Answer'}]}]}


def test_openresearcher_preserves_channels_tool_recipient_and_removes_only_reasoning():
    c=DataRequest().model_dump();row=researcher()
    examples=normalize(row,'openresearcher',c)
    assert len(examples)==3 and '<think>\nConsider evidence\n</think>' in examples[0]['response']
    assert 'browser.search' in examples[1]['response'] and 'tool_calls' in examples[1]['response']
    assert 'Observed evidence' not in examples[1]['prompt'] and 'Observed evidence' in examples[2]['prompt']
    assert 'DEVELOPER instruction' in examples[0]['prompt']
    answers=normalize(row,'openresearcher',{**c,'trace_mode':'answer_only'})
    assert len(answers)==2 and all('Consider evidence' not in example['prompt'] for example in answers)
    assert 'browser.search' in answers[0]['response'] and answers[-1]['trace_metadata']['per_response_verified'] is False


def test_chunks_of_one_research_question_share_a_split(tmp_path):
    rows=[{**researcher(chunk),'qid':qid} for qid in range(10) for chunk in range(2)]
    result=prepare(DataRequest(dataset_id='openresearcher-traces',limit=20,validation_fraction=.5).model_dump(),tmp_path/'data',tmp_path/'m.json',rows=rows,revision='fixture')
    groups=[]
    for path in [result['train_path'],result['validation_path']]:groups.append({row['task_id'] for row in map(json.loads,Path(path).read_text().splitlines())})
    assert groups[0] and groups[1] and groups[0].isdisjoint(groups[1])


def test_mimo_single_file_config_and_explicit_manifest_do_not_select_assets():
    info=SimpleNamespace(card_data=SimpleNamespace(to_dict=lambda:{'configs':[{'config_name':'code','data_files':'code.parquet'}]}),siblings=[SimpleNamespace(rfilename=name) for name in ['code.parquet','cyber.parquet','general/envs/task/verify.py']])
    source={'id':'mimo-rl-code','subset':'code','split':'train'}
    assert manifest_files(info,source)==['code.parquet']
    assert manifest_files(info,{**source,'parquet_files':['code.parquet']})==['code.parquet']
    with pytest.raises(ValueError,match='missing'):manifest_files(info,{**source,'parquet_files':['missing.parquet']})


def test_tasks_merge_keeps_distinct_verifiers_and_rejects_sft_mix(tmp_path):
    sources=[]
    for index in range(2):
        rid='agentdata_tasks'+str(index);sources.append(rid)
        result=prepare(DataRequest(dataset_id='mimo-rl-code',validation_fraction=0).model_dump(),tmp_path/'datasets/agent-data'/rid,tmp_path/'m.json',rows=[task(check='verifier-'+str(index))],revision='fixture')
        atomic_json(tmp_path/'datasets/agent-data'/rid/'result.json',result)
        atomic_json(tmp_path/'.runs'/rid/'config.json',{'stage':'environment_data'})
        atomic_json(tmp_path/'.runs'/rid/'metrics.json',{'status':'completed'})
    c={'workspace_root':str(tmp_path),'source_runs':sources,'max_export_mb':16,'split_policy':'preserve','seed':42,'validation_fraction':0}
    result=merge(c,tmp_path/'mix',tmp_path/'m.json')
    assert result['target']=='tasks' and result['counts']['train']==2 and result['duplicates']==0
    rows=list(map(json.loads,Path(result['train_path']).read_text().splitlines()))
    assert all('response' not in row for row in rows)


def test_collector_task_file_is_resolved_from_an_owned_task_pool(client,workspace,monkeypatch):
    from backend.routes import environments
    rid='agentdata_tasks'
    folder=workspace/'datasets/agent-data'/rid
    result=prepare(DataRequest(dataset_id='mimo-rl-code',validation_fraction=0).model_dump(),folder,workspace/'m.json',rows=[task()],revision='source-revision')
    atomic_json(folder/'result.json',result)
    atomic_json(workspace/'.runs'/rid/'config.json',{'stage':'environment_data'})
    atomic_json(workspace/'.runs'/rid/'metrics.json',{'status':'completed'})
    monkeypatch.setattr(environments.processes,'launch',lambda *args,**kwargs:None)
    payload={'mode':'generate','generator':'external','task_source_run':rid,'collector_argv':json.dumps([sys.executable,'collector.py','{task_file}','{output_dir}'])}
    response=client.post('/api/environments/data/jobs',json=payload)
    assert response.status_code==200,response.text
    config=json.loads((workspace/'.runs'/response.json()['run_id']/'config.json').read_text())
    assert config['task_source_file']==result['train_path'] and config['task_source_provenance']['revision']=='source-revision'
    with pytest.raises(ValueError,match='task_file'):DataRequest(**{**payload,'collector_argv':'["collector","{output_dir}"]'})
