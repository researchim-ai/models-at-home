"""Benchmark protocol, persistence and API boundaries; real harness CPU integration below."""
import json
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from backend.paths import atomic_json
from backend.routes import lab
from backend.services.benchmarking import catalog,runtime,runner


def checkpoint(folder):
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    folder.mkdir(parents=True);torch.manual_seed(42)
    tokenizer=Tokenizer(WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'Question':3,'Answer':4,'red':5,'blue':6,'cat':7,'dog':8},unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]').save_pretrained(folder)
    GPT2LMHeadModel(GPT2Config(vocab_size=9,n_layer=1,n_head=2,n_embd=16,n_positions=64,pad_token_id=1,eos_token_id=2)).save_pretrained(folder)
    return folder


def request(path,**overrides):return {'model_path':str(path),'tasks':['arc_easy'],'device':'cpu','limit':2,'num_fewshot':0,'context_tokens':64,'max_new_tokens':16,**overrides}


def test_request_rejects_unknown_or_unsafe_tasks_and_bad_protocol():
    for overrides in ({'tasks':['humaneval']},{'tasks':['arc_easy','arc_easy']},{'model_path':'demo'},{'context_tokens':32,'max_new_tokens':32},{'limit':0},{'tasks':[]}):
        with pytest.raises(ValueError):lab.BenchmarkRequest(**request('/tmp/model',**overrides))
    assert lab.BenchmarkRequest(**request('/tmp/model',limit=None)).limit is None


def test_catalog_exposes_real_protocols_and_runtime_missing(client,monkeypatch):
    monkeypatch.setattr(runtime,'runtime',lambda:{'ready':False,'python':'test-python','harness_version':None,'detail':'missing'})
    response=client.get('/api/lab/benchmarking/catalog');assert response.status_code==200
    value=response.json();assert len(value['tasks'])==len(catalog.TASKS) and value['runtime']['ready'] is False
    assert all(t['source'].startswith(('https://github.com/','https://huggingface.co/datasets/')) for t in value['tasks'])
    assert catalog.TASKS['mmlu_pro']['grouped']


def test_preflight_context_and_local_model_validation(client,workspace,monkeypatch):
    path=workspace/'models/tiny';path.mkdir(parents=True);atomic_json(path/'config.json',{'model_type':'gpt2','n_positions':32});(path/'model.safetensors').write_bytes(b'fixture')
    monkeypatch.setattr(runtime,'runtime',lambda:{'ready':True,'harness_version':catalog.VERSION})
    monkeypatch.setattr(runtime,'estimate',lambda *args:{'appears_to_fit':True,'estimated_memory_gib':1,'free_memory_gib':10})
    response=client.post('/api/lab/benchmarking/preflight',json=request(path));assert response.status_code==200
    assert response.json()['ready'] is False and response.json()['context_ok'] is False
    atomic_json(path/'config.json',{'vision_config':{}})
    # An empty vision config still identifies a multimodal architecture.
    atomic_json(path/'config.json',{'vision_config':{'hidden_size':16}})
    assert client.post('/api/lab/benchmarking/start',json=request(path)).status_code==400
    assert client.post('/api/lab/benchmarking/start',json=request(workspace/'missing')).status_code==400


def test_missing_runner_does_not_launch_worker(client,workspace,monkeypatch):
    path=workspace/'models/tiny';path.mkdir(parents=True);atomic_json(path/'config.json',{'model_type':'gpt2'});(path/'model.safetensors').write_bytes(b'fixture')
    monkeypatch.setattr(runtime,'runtime',lambda:{'ready':False,'detail':'Install pinned harness'})
    response=client.post('/api/lab/benchmarking/start',json=request(path));assert response.status_code==400
    assert 'Install pinned' in response.text
    assert not list((workspace/'.runs').glob('lab_*'))


def test_normalized_metrics_keep_stderr_counts_and_directions():
    raw={'results':{'arc_easy':{'alias':'ARC','sample_len':2,'acc,none':.5,'acc_stderr,none':.25,'invalid,none':float('nan')}},'groups':{'suite':{'acc,none':.5}},'n-samples':{'arc_easy':{'effective':2}},'higher_is_better':{'arc_easy':{'acc':True}}}
    rows=runner.normalize(raw,'arc_easy');assert len(rows)==2
    assert rows[0]['stderr']==.25 and rows[0]['samples']==2 and rows[1]['group'] is True
    assert runner.clean({'nan':float('nan')})=={'nan':None}


def test_history_and_artifacts_are_retained_after_restart(client,workspace):
    folder=workspace/'.runs/lab_saved';folder.mkdir(parents=True)
    atomic_json(folder/'config.json',{'stage':'lab_benchmarking','task':'benchmarking','model_path':'/models/model','name':'Test'})
    atomic_json(folder/'metrics.json',{'status':'completed'})
    atomic_json(folder/'artifacts/result.json',{'protocol':{'tasks':['arc_easy'],'limit':2},'protocol_sha256':'hash','partial_run':True,'rows':[{'task':'arc_easy','value':.5}],'status':'completed'})
    response=client.get('/api/lab/benchmarking/history');assert response.status_code==200
    assert response.json()['runs'][0]['partial_run'] is True
    assert client.get('/api/lab/jobs/lab_saved').json()['result']['status']=='completed'
    assert client.get('/api/lab/jobs/lab_saved/download?artifact=result').status_code==200


def test_cpu_harness_runs_real_logits_and_upstream_scorer_offline(tmp_path,monkeypatch):
    pytest.importorskip('lm_eval')
    from lm_eval.api.task import ConfigurableTask
    from datasets import Dataset,DatasetDict
    path=checkpoint(tmp_path/'model');output=tmp_path/'output';output.mkdir()
    # The dataset is the only offline fixture. Task loading, tokenization, logits,
    # multiple-choice scoring, stderr and samples use the real pinned harness.
    def offline_download(self,*args,**kwargs):
        docs=Dataset.from_list([{'question':'red cat','choices':{'label':['A','B'],'text':['red','blue']},'answerKey':'A'}, {'question':'blue dog','choices':{'label':['A','B'],'text':['red','blue']},'answerKey':'B'}])
        self.dataset=DatasetDict(train=docs,test=docs,validation=docs)
    monkeypatch.setattr(ConfigurableTask,'download',offline_download)
    c=lab.BenchmarkRequest(**request(path)).model_dump();progress=[]
    result=runner.run(c,output,progress.append,lambda:False)
    assert result['status']=='completed' and result['partial_run'] is True
    assert result['metrics']['model_requests']==4
    assert result['rows'] and all(r['samples']==2 for r in result['rows'])
    assert len((output/'records.jsonl').read_text().splitlines())==2
    assert (output/'arc_easy-harness.json').is_file()
    assert result['tasks'][0]['versions']['arc_easy']==1.0


def test_runner_continues_after_a_task_failure_and_marks_partial(tmp_path,monkeypatch):
    lm_eval=pytest.importorskip('lm_eval')
    from lm_eval.api.task import ConfigurableTask
    from datasets import Dataset,DatasetDict
    path=checkpoint(tmp_path/'model');output=tmp_path/'output';output.mkdir()
    def load(self,*args,**kwargs):
        if self.config.task=='arc_easy':raise ValueError('dataset unavailable')
        docs=Dataset.from_list([{'question':'blue dog','choices':{'label':['A','B'],'text':['red','blue']},'answerKey':'B'}]);self.dataset=DatasetDict(train=docs,test=docs,validation=docs)
    monkeypatch.setattr(ConfigurableTask,'download',load)
    result=runner.run(lab.BenchmarkRequest(**request(path,tasks=['arc_easy','arc_challenge'])).model_dump(),output,lambda _:None,lambda:False)
    assert result['status']=='partial' and result['failed_tasks']==1
    assert [t['status'] for t in result['tasks']]==['error','completed']
    assert json.loads((output/'result.json').read_text())['status']=='partial'


def test_memory_estimate_uses_inference_dtype_and_large_vocabulary(tmp_path,monkeypatch):
    import numpy as np
    from safetensors.numpy import save_file
    path=tmp_path/'model';path.mkdir();save_file({'weight':np.zeros((1024,1024),dtype=np.float32)},str(path/'model.safetensors'))
    atomic_json(path/'config.json',{'model_type':'gpt2','n_layer':2,'n_embd':32,'vocab_size':1000})
    monkeypatch.setattr(runtime.queue,'resources',lambda:{'free_ram_gib':50,'gpus':[{'id':0,'free_gib':24}]})
    small=runtime.estimate(path,'cuda',128,1)
    atomic_json(path/'config.json',{'model_type':'gpt2','n_layer':2,'n_embd':32,'vocab_size':250000})
    large=runtime.estimate(path,'cuda',32768,1)
    assert small['appears_to_fit'] is True and large['appears_to_fit'] is False
    assert large['estimated_memory_gib']>60


def test_raw_artifact_is_limited_to_catalog_and_benchmark_jobs(client,workspace):
    path=workspace/'.runs/lab_raw';path.mkdir(parents=True)
    atomic_json(path/'config.json',{'stage':'lab_benchmarking','task':'benchmarking'})
    atomic_json(path/'metrics.json',{'status':'completed'})
    atomic_json(path/'artifacts/arc_easy-harness.json',{'results':{'arc_easy':{'acc,none':.5}}})
    assert client.get('/api/lab/benchmarking/lab_raw/raw/arc_easy').status_code==200
    assert client.get('/api/lab/benchmarking/lab_raw/raw/private').status_code==400


def test_access_is_checked_once_per_gated_dataset_and_other_tasks_are_preserved(monkeypatch):
    from huggingface_hub import HfApi, constants
    from huggingface_hub.errors import GatedRepoError
    calls = []

    def denied(self, repo_id, *, repo_type):
        calls.append((repo_id, repo_type))
        import httpx
        raise GatedRepoError('Access denied', response=httpx.Response(403, request=httpx.Request('GET', 'https://huggingface.co')))

    monkeypatch.setattr(HfApi, 'auth_check', denied)
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', False)
    monkeypatch.delenv('HF_DATASETS_OFFLINE', raising=False)
    gpqa = ['gpqa_diamond_cot_zeroshot', 'gpqa_diamond_zeroshot']
    assert runtime.restricted_tasks(['arc_easy']) == []
    gated = [*gpqa, 'lingoly_context', 'lingoly_nocontext']
    assert runtime.restricted_tasks(['arc_easy', *gated]) == gated
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)
    assert runtime.restricted_tasks(gpqa) == []
    assert calls == [('Idavidrein/gpqa', 'dataset'), ('ambean/lingOly', 'dataset')]


def test_worker_gpu_measurement_overrides_physical_gpu_zero(monkeypatch):
    monkeypatch.setattr(runtime.queue, 'resources', lambda: {'free_ram_gib': 36, 'gpus': [{'id':0, 'free_gib':1}]})
    assert runtime.free_memory('cuda', 21.25) == 21.25
    assert runtime.free_memory('cuda', 0) == 0
    assert runtime.free_memory('cpu', 21) == 36


def test_benchmark_studio_adapter_loads_local_base_and_accounts_for_both(client, workspace, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from backend.services.lab import model_io

    base = checkpoint(workspace / 'models/tiny')
    run = workspace / 'out/adapter_test'
    path = run / 'final_model'
    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(base),
        LoraConfig(task_type='CAUSAL_LM', r=2, target_modules=['c_attn'], fan_in_fan_out=True),
    )
    model.save_pretrained(path)
    body = request(path)
    endpoint = '/api/lab/benchmarking/preflight'
    monkeypatch.setattr(runtime, 'runtime', lambda: {'ready': True})
    assert client.post(endpoint, json=body).status_code == 400
    config = workspace / '.runs/adapter_test/config.json'
    atomic_json(config, {'stage': 'grpo', 'output_dir': str(run), 'base_model_path': str(base)})
    result = client.post(endpoint, json=body)
    assert result.is_success, result.text
    sizes = [f.stat().st_size for p in (base, path) for f in p.glob('*.safetensors')]
    assert result.json()['memory']['weight_bytes'] == sum(sizes)
    cfg = lab.benchmark_config(lab.BenchmarkRequest(**body))
    loaded, _, _ = model_io.load(cfg)
    assert 'default' in loaded.peft_config
    atomic_json(config, {'stage': 'grpo', 'output_dir': str(run), 'base_model_path': str(workspace)})
    assert client.post(endpoint, json=body).status_code == 400
