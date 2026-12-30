"""Actual trace retention, telemetry, byte-cursor boundaries and remote-model handoff."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from backend.paths import atomic_json
from backend.routes import lab
from backend.services.benchmarking import traces,models,runtime,runner,catalog
from backend.tests.test_benchmarking import checkpoint,request


def test_trace_pages_filters_full_records_and_storage_budget(tmp_path):
    writer=traces.Writer(tmp_path,1)
    for index in range(5):writer.write({'event':'graded','benchmark':'bbh','task':'leaf','doc_id':index,'timestamp':1,'outcome':'pass' if index%2 else 'fail','prompt':'Привет '+str(index)})
    writer.close();first=traces.page(tmp_path,limit=2)
    assert len(first['rows'])==2 and first['has_more']
    second=traces.page(tmp_path,first['next_cursor'],limit=2);assert second['rows'][0]['doc_id']==2
    filtered=traces.page(tmp_path,outcome='pass',query='Привет');assert [r['doc_id'] for r in filtered['rows']]==[1,3]
    assert traces.record(tmp_path,first['rows'][0]['offset'])['prompt']=='Привет 0'
    with pytest.raises(ValueError):traces.page(tmp_path,cursor=3)
    with pytest.raises(ValueError):traces.record(tmp_path,3)
    folder=tmp_path/'capped';writer=traces.Writer(folder,1);writer.write({'output':'a'*(2*2**20)});writer.close()
    assert traces.page(folder)['meta']['truncated'] is True


def test_trace_reader_waits_for_incomplete_append_and_does_not_advance(tmp_path):
    writer=traces.Writer(tmp_path);writer.write({'event':'generated','output':'ok'});writer.close()
    path=tmp_path/'traces.jsonl';boundary=path.stat().st_size
    with path.open('ab') as handle:handle.write(b'{"event":"generated"')
    result=traces.page(tmp_path);assert result['next_cursor']==boundary
    with path.open('ab') as handle:handle.write(b'}\n')
    assert len(traces.page(tmp_path,boundary)['rows'])==1


def test_live_token_streamer_reports_actual_generated_tokens(tmp_path):
    class Tok:
        def decode(self,ids,**kwargs):return ''.join(map(str,ids))
    import torch,time
    live=traces.LiveTokens(Tok(),tmp_path,{'benchmark':'test'},time.monotonic())
    live.put(torch.tensor([[1,2,3]]));live.put(torch.tensor([4]));live.put(torch.tensor([5]));live.end()
    value=json.loads((tmp_path/'live-generation.json').read_text())
    assert value['output']=='45' and value['generated_tokens']==2 and value['ttft_seconds']>=0


def test_model_metadata_excludes_nested_weights_and_rejects_vlm(tmp_path,monkeypatch):
    import huggingface_hub
    path=tmp_path/'config.json';atomic_json(path,{'model_type':'qwen3','max_position_embeddings':8192})
    files=[SimpleNamespace(rfilename=name,size=100) for name in ['config.json','model.safetensors','tokenizer.json','other/model.safetensors','model.onnx']]
    monkeypatch.setattr(huggingface_hub.HfApi,'model_info',lambda *a,**k:SimpleNamespace(sha='commit',siblings=files))
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',lambda *a,**k:str(path))
    meta=models.inspect('org/model');assert meta['files']==['config.json','model.safetensors','tokenizer.json']
    assert meta['weight_bytes']==100 and meta['revision']=='commit'
    atomic_json(path,{'vision_config':{}})
    with pytest.raises(ValueError,match='text causal'):models.inspect('org/model')


def test_download_resolves_snapshot_and_updates_owned_run(tmp_path,monkeypatch):
    run=tmp_path/'.runs/lab_test';out=run/'artifacts';out.mkdir(parents=True);atomic_json(run/'config.json',{'task':'benchmarking'})
    c={'model_repo_id':'org/model','model_revision':'main','workspace_root':str(tmp_path),'device':'cpu','context_tokens':128}
    monkeypatch.setattr(models,'inspect',lambda *a:{'repo_id':'org/model','revision':'pinned','files':['config.json','model.safetensors'],'config':{'n_positions':128}})
    monkeypatch.setattr(runtime,'runtime',lambda:{'ready':True})
    monkeypatch.setattr(models.model_downloads,'ensure',lambda root,spec,start: {'id':'download','status':'ready','path':'/cache/snapshot'})
    resolved=models.resolve(c,out,lambda _:None,lambda:False)
    assert resolved['model_path']=='/cache/snapshot' and resolved['model_revision']=='pinned'
    assert json.loads((run/'config.json').read_text())['model_path']=='/cache/snapshot'


def test_remote_model_preflight_and_start_capture_pinned_revision(client,workspace,monkeypatch):
    metadata={'repo_id':'org/model','revision':'pinned','config':{'model_type':'qwen3','max_position_embeddings':8192},'weight_bytes':100,'files':[]}
    monkeypatch.setattr(models,'inspect',lambda *a:metadata)
    monkeypatch.setattr(runtime,'runtime',lambda:{'ready':True,'cuda_available':True,'extensions':{}})
    monkeypatch.setattr(runtime,'estimate_remote',lambda *a:{'appears_to_fit':True,'estimated_memory_gib':2,'free_memory_gib':20})
    config={'model_repo_id':'org/model','tasks':['arc_easy'],'device':'cpu'}
    response=client.post('/api/lab/benchmarking/preflight',json=config);assert response.status_code==200 and response.json()['ready']
    captured={}
    monkeypatch.setattr(lab,'launch',lambda task,c:(captured.update(c) or {'run_id':'lab_test'}))
    response=client.post('/api/lab/benchmarking/start',json=config);assert response.status_code==200
    assert captured['model_revision']=='pinned' and captured['model_repo_id']=='org/model' and captured['model_path']==''


def test_real_hf_generation_retains_live_output_grades_and_native_performance(tmp_path,monkeypatch):
    pytest.importorskip('lm_eval')
    from lm_eval.api.task import ConfigurableTask
    from datasets import Dataset,DatasetDict
    model=checkpoint(tmp_path/'model');out=tmp_path/'artifacts';out.mkdir()
    # Checkpoint defaults must not override lm-eval's per-request budget.
    generation = model / 'generation_config.json'
    atomic_json(generation, {**json.loads(generation.read_text()), 'max_new_tokens': 2048})
    def load(self,*a,**k):
        docs=Dataset.from_list([{'question':'What is 2 plus 2?','answer':'#### 4'}]);self.dataset=DatasetDict(train=docs,test=docs)
    monkeypatch.setattr(ConfigurableTask,'download',load)
    c=lab.BenchmarkRequest(**request(model,tasks=['gsm8k'],limit=1)).model_dump()
    result=runner.run(c,out,lambda _:None,lambda:False)
    page=traces.page(out,limit=100);events={row['event'] for row in page['rows']}
    assert events>={'generation_started','generated','graded'}
    assert result['performance']['generated_tokens']>0 and result['performance']['generation_tokens_per_second']>0
    assert result['performance']['ttft_samples']==1
    assert page['live']['generated_tokens']>0
    native=next(traces.record(out,r['offset']) for r in page['rows'] if r['event']=='generated')
    assert 0 < native['output_tokens'] <= c['max_new_tokens']
    assert json.loads(generation.read_text())['max_new_tokens'] == 2048
    assert native['model_input_tokens']>0 and native['model_input'] and native['native_output']
    for row in page['rows']:
        if row['event']=='generation_started':assert '#### 4' not in row['prompt']
    assert result['trace_summary']['count']==4  # 1 start, 1 output, strict + flexible grading


def test_trace_endpoints_are_owned_benchmark_only_and_bounded(client,workspace):
    run=workspace/'.runs/lab_trace';run.mkdir(parents=True);atomic_json(run/'config.json',{'task':'benchmarking'})
    writer=traces.Writer(run/'artifacts');writer.write({'event':'generated','output':'hello','benchmark':'test'});writer.close()
    assert client.get('/api/lab/benchmarking/lab_trace/traces').status_code==200
    assert client.get('/api/lab/benchmarking/lab_trace/traces?limit=101').status_code==400
    assert client.get('/api/lab/benchmarking/lab_trace/trace-record?offset=0').json()['output']=='hello'
    assert client.get('/api/lab/jobs/lab_trace/download?artifact=traces').status_code==200
    atomic_json(run/'config.json',{'task':'evaluation'})
    assert client.get('/api/lab/benchmarking/lab_trace/traces').status_code==400


def test_expanded_catalog_categories_and_lower_is_better_format():
    pytest.importorskip('lm_eval')
    from lm_eval.tasks import TaskManager
    manager=TaskManager()
    assert len(catalog.TASKS)>=86 and len(catalog.CATEGORIES)==12
    assert sum(c['count'] for c in catalog.CATEGORIES)==len(catalog.TASKS)
    for task in catalog.TASKS.values():
        if task['engine']=='lm_eval' and task['id']!='mah_aime26':assert task['id'] in manager.all_tasks
    assert catalog.TASKS['wikitext']['format']=='number'


def test_reasoning_is_retained_but_only_final_answer_is_graded(tmp_path,monkeypatch):
    pytest.importorskip('lm_eval')
    from lm_eval.api.task import ConfigurableTask
    from datasets import Dataset,DatasetDict
    model=checkpoint(tmp_path/'model');out=tmp_path/'artifacts';out.mkdir()
    def load(self,*a,**k):
        docs=Dataset.from_list([{'question':'What is 2 plus 2?','answer':'#### 4'}]);self.dataset=DatasetDict(train=docs,test=docs)
    monkeypatch.setattr(ConfigurableTask,'download',load)
    c=lab.BenchmarkRequest(**request(model,tasks=['gsm8k'],limit=1)).model_dump()
    from lm_eval.models.huggingface import HFLM
    monkeypatch.setattr(HFLM,'generate_until',lambda self,requests,*a,**k:['Let us calculate 2 + 2.</think>4' for _ in requests])
    c['think_end_token']='</think>'
    result=runner.run(c,out,lambda _:None,lambda:False)
    page=traces.page(out,limit=100);events={row['event'] for row in page['rows']}
    assert events>={'generation_started','generated','graded'}
    generated=next(traces.record(out,r['offset']) for r in page['rows'] if r['event']=='generated')
    assert generated['output']=='Let us calculate 2 + 2.</think>4'
    assert generated['reasoning']=='Let us calculate 2 + 2.' and generated['final_answer']=='4'
    assert any(r['value']==1 for r in result['rows'])


def test_legacy_dataset_adapters_preserve_upstream_prompt_and_pin_data_only():
    from backend.services.benchmarking import data_sources
    from lm_eval.tasks import TaskManager
    from datasets import Dataset
    manager=TaskManager()
    languages = [task for task in catalog.TASKS if task.startswith('belebele_')]
    assert len(languages) == 7
    for task in languages:
        c = data_sources.definition(task, manager)
        assert c['task'] == task and c['dataset_path'] == 'json'
        url = c['dataset_kwargs']['data_files']['test']
        assert url.endswith(f"@{data_sources.BELEBELE_SHA}/data/{task.removeprefix('belebele_')}.jsonl")
    for task in data_sources.PARQUET:
        c=data_sources.definition(task,manager)
        assert c['task']==task and c['dataset_path']=='parquet'
        assert all('@' in url and url.endswith('*.parquet') for url in c['dataset_kwargs']['data_files'].values())
    c=data_sources.definition('logiqa2',manager)
    assert c['dataset_path']=='json' and data_sources.LOGIQA2_COMMIT in c['dataset_kwargs']['data_files']['test']
    d=Dataset.from_list([{'text':' passage ','question':' Q? ','options':[' a ',' b '],'type':{'logic':True},'answer':1}])
    row=c['process_docs'](d)[0]
    assert row['text']=='passage' and row['question']=='Q?' and row['options']==['a','b'] and row['answer']==1


def test_long_document_grade_keeps_scores_and_does_not_mutate_export(tmp_path):
    passage = 'x' * (2**20)
    sample = {'doc': passage, 'arguments': [passage] * 4, 'acc': 1, 'filtered_resps': [.3, .4]}
    writer = traces.Writer(tmp_path)
    writer.write({'event':'graded', 'benchmark':'longbench2', 'sample':sample})
    writer.close()
    stored = traces.record(tmp_path, 0)['sample']
    assert stored['omitted_trace_fields'] == ['arguments']
    assert stored['doc'] == passage and stored['acc'] == 1
    assert stored['filtered_resps'] == [.3, .4]
    assert len(sample['arguments']) == 4 and 'omitted_trace_fields' not in sample
