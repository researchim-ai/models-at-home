"""Isolated CPU/API smoke: no user models, no GPU training, no remote model downloads."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'models-at-home'))


def free_port():
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report',default='');args=parser.parse_args()
    import requests
    import torch
    from PIL import Image
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    workspace=Path(tempfile.mkdtemp(prefix='mah-research-smoke-'));port=free_port();api_url=f'http://127.0.0.1:{port}/api'
    model=workspace/'models/smoke-random-gpt2';model.mkdir(parents=True)
    tokenizer=Tokenizer(WordLevel({'[PAD]':0,'[UNK]':1,'[EOS]':2,'red':3,'blue':4,'cat':5,'dog':6},unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]').save_pretrained(model)
    torch.manual_seed(42);GPT2LMHeadModel(GPT2Config(vocab_size=7,n_embd=16,n_layer=1,n_head=2,n_positions=32,pad_token_id=0,eos_token_id=2)).save_pretrained(model)
    def jsonl(name,rows):
        p=workspace/name;p.write_text(''.join(json.dumps(row)+'\n' for row in rows));return str(p)
    predictions=jsonl('predictions.jsonl',[{'prompt':'2+2?','prediction':'4','reference':'4'},{'prompt':'3+3?','prediction':'7','reference':'6'}])
    text=jsonl('text.jsonl',[{'text':'red cat dog'},{'text':'blue cat'}])
    Image.new('RGB',(8,8),'black').save(workspace/'black.png');Image.new('RGB',(8,8),'white').save(workspace/'white.png')
    frames=jsonl('frames.jsonl',[{'episode_id':'smoke','step':0,'prediction_image':'black.png','reference_image':'black.png'},{'episode_id':'smoke','step':1,'prediction_image':'white.png','reference_image':'black.png'}])
    actions=jsonl('actions.jsonl',[{'prediction':[[1,2],[9,9]],'reference':[[0,0],[0,0]],'action_mask':[1,0]}])
    captured=[]
    class Policy(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])));captured.append(payload)
            prompt=payload['messages'][0]['content'];numbers=[int(n) for n in re.findall(r'\d+',prompt)]
            answer=str(sum(numbers)) if payload['model']=='scripted-b' else 'wrong'
            raw=json.dumps({'choices':[{'message':{'content':answer},'finish_reason':'stop'}]}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(raw)
    policy=ThreadingHTTPServer(('127.0.0.1',0),Policy);threading.Thread(target=policy.serve_forever,daemon=True).start()
    log=(workspace/'api.log').open('w')
    env={**os.environ,'MODELS_AT_HOME_ROOT':str(workspace),'CUDA_VISIBLE_DEVICES':'','MAH_API_TOKEN':'smoke-local-token','MAH_ENV_POLICY_TOKEN':'smoke-policy-token','OMP_NUM_THREADS':'2'}
    server=subprocess.Popen([sys.executable,'-m','uvicorn','backend.api:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=log,stderr=log)
    session=requests.Session();session.headers['X-Studio-Token']='smoke-local-token'
    report={'workspace':str(workspace),'scope':'tiny/random CPU models and scripted policy; integration checks, not trained-model quality or GPU validation','checks':[]}
    def request(method,path,payload=None):
        r=session.request(method,api_url+path,json=payload,timeout=120)
        if not r.ok:raise RuntimeError(path+': '+r.text)
        return r.json()
    def wait(identifier,environment=False):
        path=('/environments/data/jobs/' if environment else '/lab/jobs/')+identifier;deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            value=request('GET',path)
            if not value['running'] and value['metrics']['status'] in ('completed','error','stopped'):
                if value['metrics']['status']!='completed':raise RuntimeError(str(value))
                return value['result']
            time.sleep(.1)
        raise RuntimeError('Job timed out: '+identifier)
    def job(path,payload):
        identifier=request('POST',path,payload)['run_id'];result=wait(identifier)
        report['checks'].append({'operation':path,'run_id':identifier,'completed':True});return identifier,result
    try:
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            try:
                if session.get(api_url+'/system/health',timeout=1).ok:break
            except requests.RequestException:pass
            if server.poll() is not None:raise RuntimeError((workspace/'api.log').read_text()[-5000:])
            time.sleep(.1)
        first=request('POST','/environments/data/jobs',{'mode':'generate','generator':'arithmetic','seed':7,'limit':6,'validation_fraction':0})['run_id'];wait(first,True)
        second=request('POST','/environments/data/jobs',{'mode':'generate','generator':'arithmetic','seed':13,'limit':6,'validation_fraction':0})['run_id'];wait(second,True)
        identifier,result=job('/lab/evaluation',{'dataset_path':predictions});assert result['metrics']['prediction:exact_match']==.5
        report['saved_prediction_accuracy']=result['metrics']['prediction:exact_match']
        _,result=job('/lab/evaluation',{'mode':'endpoint','dataset_path':predictions,'endpoint_a':{'url':f'http://127.0.0.1:{policy.server_port}/v1','model':'scripted-a'},'endpoint_b':{'url':f'http://127.0.0.1:{policy.server_port}/v1','model':'scripted-b'}})
        assert result['metrics']['A:exact_match']==0 and result['metrics']['B:exact_match']==1
        assert all(set(p['messages'][0])=={'role','content'} and 'reference' not in p for p in captured)
        _,result=job('/lab/evaluation',{'mode':'perplexity','dataset_path':text,'model_path':str(model),'context_tokens':16});assert result['metrics']['local:predicted_tokens']==3
        _,result=job('/lab/evaluation',{'modality':'action','dataset_path':actions});assert result['metrics']['paired:action_mae']==1.5
        frame_id,result=job('/lab/evaluation',{'modality':'world','dataset_path':frames});assert [r['pixel_mse'] for r in result['horizon_summary']]==[0,1]
        assert session.get(api_url+f'/lab/jobs/{frame_id}/images/1/prediction',timeout=10).headers['content-type']=='image/png'
        _,result=job('/lab/interpretability',{'model_path':str(model),'module':'transformer.h.0','clean_prompt':'red cat','corrupt_prompt':'blue cat','position':0});assert any(t['gradient_rms']>0 for t in result['tokens'])
        version_id,result=job('/lab/data/versions',{'source_run':first,'name':'Smoke edited version','edits':[{'split':'train','index':0,'record':{'prompt':'new question','response':'new answer'}}]});assert result['counts']['train']==6
        _,mix=job('/lab/data/mix',{'source_runs':[first,second],'source_weights':{first:3,second:1},'train_samples':8});assert mix['counts']['train']==8
        sample=json.loads(Path(mix['train_path']).read_text().splitlines()[0]);validation=jsonl('audit-validation.jsonl',[sample])
        _,result=job('/lab/data/audit',{'train_path':mix['train_path'],'validation_path':validation});assert result['leakage']['same_input']>=1
        entry=request('POST','/lab/queue',{'kind':'interpretability','payload':{'model_path':'demo','module':'blocks.0','position':5},'name':'Smoke queued CPU intervention','resource':'cpu','memory_gib':1})
        request('PUT','/lab/queue',{'enabled':True});deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            state=request('GET','/lab/queue');row=next(r for r in state['entries'] if r['id']==entry['id'])
            if row['status'] in ('completed','error','stopped'):break
            time.sleep(.2)
        assert row['status']=='completed',row;request('PUT','/lab/queue',{'enabled':False});report['queue_run_id']=row['run_id']
        catalog=request('GET','/lab/inventory');selected=next(m for m in catalog['models'] if m['path']==str(model))
        export_id=request('POST','/lab/models/'+selected['id']+'/export')['run_id'];result=wait(export_id)
        response=session.get(api_url+f'/lab/jobs/{export_id}/download?artifact=archive',timeout=60);assert response.ok
        import zipfile
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:assert 'model.safetensors' in archive.namelist() and 'studio-export-manifest.json' in archive.namelist()
        report['archive_bytes']=len(response.content);report['archive_sha256']=hashlib.sha256(response.content).hexdigest()
        moved=request('POST','/lab/models/'+selected['id']+'/trash');assert not model.exists();request('POST','/lab/models/trash/'+moved['id']+'/restore');assert model.exists()
        request('PUT','/lab/experiments/'+identifier+'/tags',{'tags':['smoke','cpu']});assert 'smoke' in request('GET','/lab/experiments/'+identifier)['tags']
        report['registered_experiments']=len(catalog['experiments']);report['success']=True
        destination=Path(args.report) if args.report else workspace/'validation.json';destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'success':True,'report':str(destination),'workspace':str(workspace),'checks':len(report['checks']),'queue_run_id':row['run_id']}))
    finally:
        try:request('PUT','/lab/queue',{'enabled':False})
        except Exception:pass
        server.terminate()
        try:server.wait(timeout=15)
        except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
        policy.shutdown();policy.server_close();session.close();log.close()


if __name__=='__main__':main()
