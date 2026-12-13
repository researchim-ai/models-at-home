"""Real API + pinned harness smoke, using downloaded ARC/GSM8K and random local weights.

This validates integration, not model quality. No user's model or GPU is used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report',default='');parser.add_argument('--modern',action='store_true');parser.add_argument('--expanded',action='store_true');parser.add_argument('--download',action='store_true');parser.add_argument('--frontier',action='store_true');args=parser.parse_args()
    import requests
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    workspace=Path(tempfile.mkdtemp(prefix='mah-benchmark-smoke-'));model=workspace/'models/smoke-random-gpt2';model.mkdir(parents=True)
    torch.manual_seed(42);torch.set_num_threads(2)
    tok=Tokenizer(WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'Question':3,'Answer':4,'red':5,'blue':6,'4':7},unk_token='[UNK]'));tok.pre_tokenizer=Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]').save_pretrained(model)
    GPT2LMHeadModel(GPT2Config(vocab_size=8,n_layer=1,n_head=2,n_embd=16,n_positions=8192 if args.modern or args.expanded or args.frontier else 128,pad_token_id=1,eos_token_id=2)).save_pretrained(model)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    token='isolated-benchmark-smoke';session=requests.Session();session.headers['X-Studio-Token']=token
    env=dict(os.environ,MODELS_AT_HOME_ROOT=str(workspace),MAH_API_TOKEN=token,MAH_LAB_PYTHON=sys.executable,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'models-at-home'))
    log=(workspace/'api.log').open('w');process=subprocess.Popen([sys.executable,'-m','uvicorn','backend.api:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=log,stderr=log)
    base=f'http://127.0.0.1:{port}/api'
    def call(method,path,**kwargs):
        response=session.request(method,base+path,timeout=30,**kwargs);response.raise_for_status();return response.json()
    def wait(identifier):
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            value=call('GET','/lab/jobs/'+identifier)
            if not value['running'] and value['metrics']['status'] in ('completed','error','stopped'):
                assert value['metrics']['status']=='completed',value
                return value
            time.sleep(.3)
        raise RuntimeError('Smoke worker timeout')
    try:
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            try:
                if call('GET','/system/health'):break
            except requests.RequestException:time.sleep(.2)
        catalog=call('GET','/lab/benchmarking/catalog');assert catalog['runtime']['ready'],catalog
        tasks=['mah_aime26','aime25','math500_math_verify','ifbench','evalplus_humaneval','evalplus_mbpp','livecodebench_v6'] if args.modern else ['arc_easy','gsm8k']
        if args.expanded:tasks=['bbh_cot_zeroshot_boolean_expressions','logiqa2','logiqa','belebele_eng_Latn','drop','wikitext']
        if args.frontier:tasks=['bbeh_mini','bbeh_full','hmmt_feb_2026_math_verify','smallmath_2026_math_verify','apex_2025_math_verify']
        config={'name':'Modern benchmark integration smoke · random model' if args.modern else 'Real ARC + GSM8K integration smoke · random model','model_path':str(model),'tasks':tasks,'device':'cpu','limit':1 if args.modern else 2,'num_fewshot':0,'context_tokens':8192 if args.modern or args.expanded or args.frontier else 128,'max_new_tokens':16,'seed':42}
        if args.frontier:config.update(name='Recent public benchmark integration smoke · random model',limit=1,context_tokens=512,overflow_policy='allow_truncation')
        if args.download:config.update(model_path='',model_repo_id='hf-internal-testing/tiny-random-gpt2',model_revision='main',context_tokens=512,overflow_policy='allow_truncation')
        preflight=call('POST','/lab/benchmarking/preflight',json=config);assert preflight['ready'],preflight
        identifier=call('POST','/lab/benchmarking/start',json=config)['run_id'];job=wait(identifier);result=job['result']
        assert result['status']=='completed',result['tasks']
        assert all(task['status']=='completed' for task in result['tasks'])
        assert {row['benchmark'] for row in result['rows']}==set(tasks)
        if not args.frontier:assert all(row['samples']==(1 if args.modern else 2) for row in result['rows'])
        artifact=session.get(base+'/lab/jobs/'+identifier+'/download?artifact=records',timeout=10);artifact.raise_for_status()
        saved=[json.loads(line) for line in artifact.text.splitlines()]
        assert len(saved)>0 if args.expanded or args.frontier else len(saved)==(7 if args.modern else 6)  # GSM8K logs strict and flexible answer-extraction filters.
        assert len({(row['benchmark'],row['doc_id']) for row in saved})>0 if args.expanded or args.frontier else len({(row['benchmark'],row['doc_id']) for row in saved})==(7 if args.modern else 4)
        trace=call('GET',f'/lab/benchmarking/{identifier}/traces?limit=100')
        assert any(row['event']=='generated' for row in trace['rows'])
        assert any(row['event']=='graded' for row in trace['rows'])
        assert result['performance']['generated_tokens']>0
        assert result['performance']['ttft_samples']>0
        generated=next(row for row in trace['rows'] if row['event']=='generated')
        full=call('GET',f"/lab/benchmarking/{identifier}/trace-record?offset={generated['offset']}")
        assert full['model_input_tokens']>0 and full['model_input'] and full['native_output']
        if args.download:
            assert job['config']['model_revision']!='main' and Path(job['config']['model_path']).is_dir()
        history=call('GET','/lab/benchmarking/history');assert any(row['id']==identifier for row in history['runs'])
        # The same runner also works through durable serial scheduling.
        queue=call('POST','/lab/queue',json={'kind':'benchmarking','name':'Queued ARC smoke','payload':{**config,'tasks':['arc_easy'],'limit':1},'resource':'cpu','memory_gib':1})
        call('PUT','/lab/queue',json={'enabled':True})
        deadline=time.monotonic()+120;queued=None
        while time.monotonic()<deadline:
            state=call('GET','/lab/queue');queued=next(row for row in state['entries'] if row['id']==queue['id'])
            if queued['status'] in ('completed','error','interrupted'):break
            time.sleep(.3)
        assert queued['status']=='completed',queued
        call('PUT','/lab/queue',json={'enabled':False})
        report={'success':True,'workspace':str(workspace),'run_id':identifier,'harness_version':result['harness_version'],'device':'cpu','weights':'random tiny GPT2; integration only; scores are not a quality claim','dataset_source':'actual upstream modern datasets; official IFBench, Math-Verify and Docker code scorers' if args.modern else 'actual upstream ARC Easy and GSM8K downloaded by lm-eval','tasks':result['tasks'],'rows':result['rows'],'sample_records':len(saved),'unique_examples':len({(row['benchmark'],row['doc_id']) for row in saved}),'artifact_sha256':hashlib.sha256(artifact.content).hexdigest(),'queue_status':queued['status'],'performance':result['performance'],'trace_summary':result['trace_summary'],'model_source':result.get('model_source'),'automatic_download':args.download,'catalog_variants':len(catalog['tasks']),'protocol_sha256':result['protocol_sha256']}
        target=Path(args.report) if args.report else workspace/'validation.json';target.write_text(json.dumps(report,indent=2));print(json.dumps({'success':True,'report':str(target),'workspace':str(workspace)}))
    finally:
        process.terminate()
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        log.close()


if __name__=='__main__':main()
