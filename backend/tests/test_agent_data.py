import json
from pathlib import Path
import time
import pytest
from PIL import Image
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare,normalize


def config(**kwargs):return DataRequest(**kwargs).model_dump()


@pytest.mark.parametrize('generator',['arithmetic','tool-calls'])
def test_generated_data_deterministic_group_split_and_native_sft_loader(tmp_path,generator):
    c=config(mode='generate',generator=generator,limit=100)
    first=prepare(c,tmp_path/'a',tmp_path/'a.json');second=prepare(c,tmp_path/'b',tmp_path/'b.json')
    assert first['counts']==second['counts'] and first['counts']['train']>0 and first['counts']['validation']>0
    for split in ['train','validation']:
        assert (tmp_path/'a'/f'{split}.jsonl').read_bytes()==(tmp_path/'b'/f'{split}.jsonl').read_bytes()
    groups=[{json.loads(line)['source_group'] for line in (tmp_path/'a'/f'{split}.jsonl').read_text().splitlines()} for split in ['train','validation']]
    assert not groups[0].intersection(groups[1])
    if generator=='tool-calls':assert 'Available tools' in Path(first['train_path']).read_text() and 'TOOL:' in Path(first['train_path']).read_text()
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from homellm.training.sft import SFTDataset
    inner=Tokenizer(WordLevel({'[UNK]':0,'[EOS]':1},unk_token='[UNK]'));inner.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=inner,unk_token='[UNK]',eos_token='[EOS]')
    data=SFTDataset(first['train_path'],tokenizer,seq_len=1024,sft_columns={'format':'chat','messages':'messages'},shard=False)
    example=next(iter(data))
    assert example['input_ids'].numel() and (example['labels']!=-100).any()


def test_all_curated_schema_converters_preserve_targets_and_tools(tmp_path):
    c=config(validation_fraction=0)
    fixtures={
      'messages':{'messages':[{'role':'user','content':'Hi'},{'role':'assistant','content':'Hello'}]},
      'conversations':{'conversations':[{'from':'human','value':'Use tool'},{'from':'gpt','value':'<tool_call>add</tool_call>'}],'tools':'{"add":{}}'},
      'code':{'input':'Implement add','output':'def add(a,b): return a+b'},
      'math':{'problem':'2+2','solution':'4'},
      'swe':{'resolved':True,'messages':[{'role':'user','content':'Fix bug'},{'role':'assistant','content':None,'tool_calls':[{'function':{'name':'shell','arguments':'pwd'}}]},{'role':'tool','content':'/work'},{'role':'assistant','content':'Fixed'}],'tools':[{'name':'shell'}]},
      'preferences':{'prompt':'p','chosen':[{'role':'user','content':'p'},{'role':'assistant','content':'good'}],'rejected':[{'role':'user','content':'p'},{'role':'assistant','content':'bad'}]},
    }
    for schema,row in fixtures.items():
        result=normalize(row,schema,c);assert result
        if schema!='preferences':assert result[0]['messages'][-1]['role']=='assistant' and result[0]['response']
        else:assert result[0]['chosen']!=result[0]['rejected']
    assert normalize({**fixtures['swe'],'resolved':False},'swe',c)==[]
    result=normalize(fixtures['swe'],'swe',c)
    assert 'tool_calls' in result[0]['response'] and '/work' in result[-1]['prompt'] and 'shell' in result[-1]['prompt']


def test_vlm_import_materializes_images_and_uses_real_vlm_loader(tmp_path):
    from homellm.training.vlm_data import VLMJsonlDataset,load_image
    image=tmp_path/'chart.png';Image.new('RGB',(24,24),'red').save(image)
    source=tmp_path/'source.jsonl';source.write_text(json.dumps({'question':'What color?','answer':'red','screenshot':'chart.png'})+'\n')
    c=config(mode='import',local_path=str(source),target='vlm',prompt_field='question',response_field='answer',image_field='screenshot',validation_fraction=0)
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json');assert result['target']=='vlm'
    data=VLMJsonlDataset(result['train_path']);assert len(data)==1
    assert data[0]['target_text']=='red' and load_image(data[0]['image_refs'][0]).size==(24,24)
    assert (tmp_path/'out/manifest.json').is_file()


def test_nested_rollout_mapping_dedup_and_invalid_diagnostics(tmp_path):
    c=config(mode='import',local_path='provided-by-test.jsonl',messages_field='trace.messages',prompt_field='task.question',response_field='result.output.0.text',validation_fraction=0)
    row={'task':{'question':'test'},'result':{'output':[{'text':'answer'}]}}
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json',rows=[row,row,{'task':{'question':'missing answer'}}])
    assert result['counts']['train']==1 and result['invalid']==1 and result['diagnostics']
    with pytest.raises(ValueError,match='No compatible'):
        prepare(c,tmp_path/'bad',tmp_path/'bad.json',rows=[{}])


def test_image_groups_cannot_cross_train_validation(tmp_path):
    rows=[]
    for i in range(12):
        for question in ['first question','different question']:
            rows.append({'image':Image.new('RGB',(24,24),(i*17,20,60)),'query':question,'label':['yes']})
    c=config(dataset_id='chartqa',limit=24,validation_fraction=.5)
    result=prepare(c,tmp_path/'data',tmp_path/'metrics.json',rows=rows,revision='fixture-sha')
    groups=[]
    for split in ['train','validation']:
        records=[json.loads(line) for line in (tmp_path/'data'/f'{split}.jsonl').read_text().splitlines()]
        assert records;groups.append({row['source_group'] for row in records})
    assert not groups[0].intersection(groups[1])


def test_preparation_worker_api_and_no_automatic_preference_training(client,workspace):
    catalog=client.get('/api/environments/data/catalog').json()
    assert {'agents','coding','tools','vision','preferences'}<={row['category'] for row in catalog['datasets']}
    assert any(row['name']=='NeMo Gym' for row in catalog['frameworks'])
    response=client.post('/api/environments/data/jobs',json={'mode':'generate','generator':'arithmetic','limit':20,'validation_fraction':0})
    assert response.status_code==200,response.text
    run_id=response.json()['run_id'];deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        job=client.get(f'/api/environments/data/jobs/{run_id}').json()
        if not job['running'] and job['metrics']['status'] in ('completed','error'):break
        time.sleep(.05)
    assert job['metrics']['status']=='completed',(job,(workspace/'.runs'/run_id/'stderr.log').read_text())
    assert job['result']['counts']['train']==20
    assert client.post('/api/environments/data/jobs',json={'dataset_id':'unknown'}).status_code==422
    assert client.post('/api/environments/data/jobs',json={'mode':'import'}).status_code==422
    assert client.post('/api/environments/data/jobs/missing/stop').status_code==404


def test_reasoning_content_and_tool_calls_survive_and_answer_only_removes_explicit_reasoning():
    from backend.services.environments.agent_data import conversation
    messages=[{'role':'user','content':'Use calculator'},{'role':'assistant','content':None,'reasoning_content':'Need to add numbers','tool_calls':[{'id':'a','function':{'name':'add','arguments':'{"a":1,"b":2}'}}]},{'role':'tool','tool_call_id':'a','content':'3'},{'role':'assistant','reasoning_content':'Tool returned three','content':'3'}]
    traces=conversation(messages)
    assert '<think>\nNeed to add numbers\n</think>' in traces[0]['response']
    assert 'tool_calls' in traces[0]['response'] and 'TOOL: 3' in traces[-1]['prompt'] and 'tool_call_id' in traces[-1]['prompt']
    answers=conversation(messages,trace_mode='answer_only')
    assert all('Need to add numbers' not in row['prompt']+row['response'] for row in answers)
    assert 'tool_calls' in answers[0]['response'] and answers[-1]['response']=='3'
    c=config(trace_mode='answer_only')
    assert normalize({'input':'Solve','output':'<think>long reasoning</think>\nfinal'},'code',c)[0]['response']=='final'
    assert normalize({'input':'Solve','output':'Unmarked reasoning is preserved.'},'code',c)[0]['response']=='Unmarked reasoning is preserved.'


def test_large_model_trace_schemas_provenance_and_aggregate_rewards():
    c=config()
    row={'instance_id':'issue-1','trajectory_id':'trace-1','resolved':1,'trajectory':[{'role':'user','content':'Fix bug'},{'role':'assistant','content':'Fixed','reasoning_content':'Inspect code'}],'tools':[]}
    converted=normalize(row,'nebius',c)
    assert converted[0]['trace_metadata']['resolved']==1 and '480B' in converted[0]['trace_metadata']['teacher']
    assert normalize({**row,'resolved':0},'nebius',c)==[]
    assert normalize({**row,'resolved':0},'nebius',{**c,'successful_only':False})
    synthetic={'problem_id':'task','prompt':'Compute','large/model_responses':['<think>work</think>42','43'],'large/model_avg_reward':.5,'other/model_responses':['bad'],'other/model_avg_reward':0.}
    examples=normalize(synthetic,'synthetic2',{**c,'min_average_reward':.5})
    assert len(examples)==2 and examples[0]['trace_metadata']=={'teacher':'large/model','source_model_average_reward':.5,'per_response_verified':False}
    assert len(normalize({'problem':'code task','solutions':['code A','code B']},'solutions',c))==2
    # HF JSON features may materialize each message as a JSON string.
    assert normalize({'messages':[json.dumps({'role':'user','content':'a'}),json.dumps({'role':'assistant','content':'b','reasoning_content':'c'})]},'messages',c)[0]['response'].endswith('b')


def test_offset_closes_source_without_reading_past_requested_sample(tmp_path):
    closed=[]
    def stream():
        try:
            yield {'prompt':'skip','response':'0'}
            yield {'prompt':'keep','response':'1'}
            raise AssertionError('Read beyond the requested slice')
        finally:closed.append(True)
    c=config(mode='import',local_path='mock.jsonl',source_offset=1,limit=1,validation_fraction=0)
    result=prepare(c,tmp_path/'data',tmp_path/'metrics.json',rows=stream())
    row=json.loads(Path(result['train_path']).read_text())
    assert row['prompt']=='keep' and result['source_offset']==1 and closed==[True]


def test_repeated_problem_traces_stay_in_one_split(tmp_path):
    rows=[]
    for number in range(20):
        for variant in range(2):rows.append({'problem_id':f'p{number}','prompt':f'question {number} variant {variant}','response':'answer'})
    c=config(mode='import',local_path='mock.jsonl',limit=40,validation_fraction=.5)
    result=prepare(c,tmp_path/'data',tmp_path/'metrics.json',rows=rows)
    splits=[]
    for path in [result['train_path'],result['validation_path']]:
        splits.append({row['source_group'] for row in map(json.loads,Path(path).read_text().splitlines())})
    assert splits[0] and splits[1] and not splits[0].intersection(splits[1])


def test_hub_parquet_bounded_reader_closes_native_file(tmp_path,monkeypatch):
    import io
    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq
    import datasets
    from types import SimpleNamespace
    from backend.services.environments.hub_stream import rows
    from backend.services.environments.agent_data import opened_rows
    table=pa.Table.from_pylist([{'input':'first','output':'answer'},{'input':'second','output':'other'}])
    sink=io.BytesIO();pq.write_table(table,sink);handle=io.BytesIO(sink.getvalue())
    monkeypatch.setattr(fsspec,'open',lambda *a,**k:handle)
    monkeypatch.setattr(datasets,'load_dataset_builder',lambda *a,**k:SimpleNamespace(config=SimpleNamespace(data_files={'train':['fixture.parquet']}),info=SimpleNamespace(features=None)))
    with opened_rows(rows({'repo':'fixture','subset':'default','split':'train'},'a'*40)) as stream:
        assert next(stream)['input']=='first'
    assert handle.closed


def test_hub_json_feature_messages_do_not_require_datasets_json_decoder(monkeypatch):
    import io,fsspec
    from backend.services.environments.hub_stream import rows
    from backend.services.environments.agent_data import opened_rows
    handle=io.StringIO(json.dumps({'messages':[{'role':'user','content':'task'},{'role':'assistant','content':'final','reasoning_content':'reason'}]})+'\n')
    monkeypatch.setattr(fsspec,'open',lambda *a,**k:handle)
    with opened_rows(rows({'repo':'fixture','json_files':['data/train.jsonl']},'b'*40)) as stream:
        row=next(stream)
        assert '<think>' in normalize(row,'messages',config())[0]['response']
    assert handle.closed


def test_pinned_manifest_selects_only_requested_training_files():
    from types import SimpleNamespace
    from backend.services.environments.hub_stream import manifest_files
    info=SimpleNamespace(card_data=SimpleNamespace(to_dict=lambda:{'configs':[{'config_name':'default','data_files':[{'split':'train','path':'data/train-*.parquet'},{'split':'test','path':'data/test-*.parquet'}]}]}),siblings=[SimpleNamespace(rfilename=name) for name in ['data/test-0.parquet','README.md','data/train-1.parquet','data/train-0.parquet']])
    source={'id':'trace','subset':'default','split':'train'}
    assert manifest_files(info,source)==['data/train-0.parquet','data/train-1.parquet']


def test_swe_trace_json_dialogs_success_filter_and_teacher_provenance():
    row={'messages':json.dumps([{'role':'user','content':'Fix repository bug'},{'role':'assistant','content':'Investigate','reasoning_content':'Check the caller'},{'role':'tool','content':'test failed'},{'role':'assistant','content':'Apply repair'}]),'resolved':1,'instance_id':'repo-issue','traj_id':'run-a','model':'source-teacher'}
    result=normalize(row,'swe_trace',config())
    assert len(result)==2 and '<think>\nCheck the caller\n</think>' in result[0]['response']
    assert result[-1]['trace_metadata']['teacher']=='source-teacher'
    assert result[-1]['trace_metadata']['trajectory_id']=='run-a'
    assert 'test failed' in result[-1]['prompt']
    assert normalize({**row,'resolved':-1},'swe_trace',config())==[]
    assert normalize({**row,'resolved':0},'swe_trace',config(successful_only=False))
    updated=normalize({**row,'metadata':{'teacher_model':{'name':'new-teacher','reasoning_effort':'high'}}},'swe_trace',config())
    assert updated[0]['trace_metadata']['teacher']=={'name':'new-teacher','reasoning_effort':'high'}


def test_adp_system_instruction_and_execution_feedback_are_preserved():
    row={'id':'episode-a','system':'Use this exact tool protocol.','conversations':[{'from':'human','value':'Solve task'},{'from':'gpt','value':'run tool'},{'from':'human','value':'Wrong answer; retry'},{'from':'gpt','value':'revised action'}]}
    result=normalize(row,'adp',config())
    assert len(result)==2
    assert result[-1]['prompt'].startswith('SYSTEM: Use this exact tool protocol.')
    assert 'Wrong answer; retry' in result[-1]['prompt'] and result[-1]['response']=='revised action'
    assert result[0]['trace_metadata']=={'trajectory_id':'episode-a','conversion':'ADP OpenHands SFT','per_response_verified':False}
    assert row['conversations'][0]['from']=='human'  # Do not mutate cached source rows.


def test_swesmith_projection_excludes_giant_patch_and_preserves_task_groups(tmp_path):
    from backend.services.environments.data_catalog import dataset
    source=dataset('swesmith-tool')
    assert 'patch' not in source['read_columns'] and 'messages' in source['read_columns']
    rows=[{'instance_id':f'task-{i}','resolved':True,'model':'teacher','messages':json.dumps([{'role':'user','content':f'variant {j} of {i}'},{'role':'assistant','content':'fix'}])} for i in range(12) for j in range(2)]
    result=prepare(config(dataset_id='swesmith-tool',limit=len(rows),validation_fraction=.5),tmp_path/'data',tmp_path/'metrics.json',rows=rows,revision='fixture')
    groups=[{row['source_group'] for row in map(json.loads,Path(path).read_text().splitlines())} for path in [result['train_path'],result['validation_path']]]
    assert groups[0] and groups[1] and groups[0].isdisjoint(groups[1])
