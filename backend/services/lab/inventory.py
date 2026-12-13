"""Workspace-wide inventories. API discovery never imports a model runtime."""
import hashlib
import json
import math
from pathlib import Path
from backend.paths import safe_id,atomic_json
from backend.services import processes
from backend.services.metrics import snapshot,history

CREDENTIALS={'token','api_key','password','secret','access_token','hf_token','authorization','hub_token'}


def read(path,default=None):
    try:
        if path.is_symlink() or path.stat().st_size>8*2**20:return default if default is not None else {}
        value=json.loads(path.read_text())
        return value
    except (OSError,ValueError):return default if default is not None else {}


def public(value):
    if isinstance(value,dict):return {k:'[redacted]' if k.casefold() in CREDENTIALS or k.casefold().endswith('_api_key') else public(v) for k,v in value.items()}
    if isinstance(value,list):return [public(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def kind(config,identifier=''):
    stage=str(config.get('stage') or '')
    if stage.startswith('lab_'):return stage[4:]
    if stage=='environment_data':return 'environment'
    for name in ('vlm','vla','diffusion','world'):
        if stage.startswith(name) or identifier.startswith(name+'_'):return name
    return 'llm' if stage in ('pretrain','continual_pretrain','sft','grpo') else 'other'


def experiments(root,limit=300):
    rows=[]
    for path in sorted((root/'.runs').glob('*/config.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:limit]:
        if path.is_symlink() or not path.resolve().is_relative_to((root/'.runs').resolve()):continue
        c=read(path);m=read(path.with_name('metrics.json'))
        if not isinstance(c,dict) or not isinstance(m,dict):continue
        running=processes.is_running(path.parent)
        status=m.get('status','unknown')
        if not running and status not in ('completed','error','stopped','unknown'):status='interrupted'
        rows.append({'id':path.parent.name,'kind':kind(c,path.parent.name),'name':c.get('experiment_name') or c.get('name') or path.parent.name,
                     'created_at':path.stat().st_mtime,'running':running,'status':status,'config':public(c),'metrics':snapshot(m),
                     'history':history(m,500),'provenance':public(read(path.with_name('launch-provenance.json'))),'tags':read(path.with_name('lab-tags.json'),[]),
                     'dataset':c.get('dataset_path') or c.get('data_path') or c.get('dataset_id'),
                     'model':c.get('model_path') or c.get('model_id') or c.get('model_type')})
    return rows


def experiment(root,identifier):
    folder=safe_id(root/'.runs',identifier)
    if not (folder/'config.json').is_file():raise ValueError('Run not found')
    c=read(folder/'config.json');m=read(folder/'metrics.json')
    return {'id':identifier,'provenance':public(read(folder/'launch-provenance.json')),'config':public(c),'metrics':public(m),'history':history(m,1000),'result':public(read(folder/'result.json')),
            'tags':read(folder/'lab-tags.json',[])}


def model_id(path):return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:24]


def model_files(path):
    if path.is_file():yield path;return
    count=0
    for file in path.rglob('*'):
        if file.is_symlink():
            cache=path.parent.parent/'blobs' if path.parent.name=='snapshots' else None
            if cache is None or not file.resolve().is_relative_to(cache.resolve()):raise ValueError('Model artifact symlink escapes the known Hugging Face blob cache')
        if file.is_file():
            count+=1
            if count>20000:raise ValueError('At most 20,000 files per model artifact')
            yield file


def models(root):
    from backend.routes import models as route
    candidates=route.list_local_models()['models']+route.list_trained_models()['models']
    for run in experiments(root):
        c=read(root/'.runs'/run['id']/'config.json');out=c.get('output_dir')
        folder=Path(out).expanduser() if out else root/'out'/run['id']
        if folder.is_dir() and folder.resolve().is_relative_to((root/'out').resolve()):
            for child in folder.iterdir():
                if child.is_dir() and (child.name.startswith('checkpoint') or child.name in ('best','last','final','final_model')):
                    candidates.append({'path':str(child),'name':run['name']+' / '+child.name,'type':'checkpoint','run_id':run['id']})
    found={}
    runs=experiments(root)
    for row in candidates:
        p=Path(row['path']).expanduser()
        if not p.exists() or p.is_symlink():continue
        identifier=model_id(p)
        if identifier in found:continue
        try:
            files=list(model_files(p));size=sum(f.stat().st_size for f in files)
        except (OSError,ValueError):continue
        if len(files)>20000:continue
        config=read(p/'config.json') if p.is_dir() else {}
        adapter=read(p/'adapter_config.json') if p.is_dir() else {}
        linked=[]
        for run in runs:
            out=run['config'].get('output_dir')
            if out and p.resolve().is_relative_to(Path(out).expanduser().resolve()):linked.append(run['id'])
        owned=any(p.resolve().is_relative_to((root/name).resolve()) and p.resolve()!=(root/name).resolve() for name in ('models','out'))
        found[identifier]={**row,'id':identifier,'path':str(p.resolve()),'size_bytes':size,'files':len(files),'config':public(config),'adapter':public(adapter),
                           'base_model':adapter.get('base_model_name_or_path'),'run_ids':linked,'owned':owned,'can_trash':owned,
                           'format':'adapter' if adapter else 'gguf' if p.suffix=='.gguf' else 'hf' if config.get('model_type') else 'native'}
    return list(found.values())


def get_model(root,identifier):
    result=next((row for row in models(root) if row['id']==identifier),None)
    if result is None:raise ValueError('Model is not registered in this workspace')
    return result


def model_in_use(root,path):
    path=Path(path).resolve()
    for row in experiments(root):
        if not row['running']:continue
        c=read(root/'.runs'/row['id']/'config.json')
        for key in ('model_path','resume_from_checkpoint','output_dir','adapter_path','tokenizer_path'):
            if c.get(key):
                other=Path(c[key]).expanduser().resolve()
                if other==path or other.is_relative_to(path) or path.is_relative_to(other):return True
    from backend.routes import chat,vlm
    for value in (getattr(chat,'_loaded_model_path',None),getattr(vlm,'_vlm_state',{}).get('path')):
        if value:
            other=Path(value).expanduser().resolve()
            if other==path or other.is_relative_to(path) or path.is_relative_to(other):return True
    return False


def dataset_catalog(root):
    result=[]
    for run in experiments(root):
        if run['kind']!='environment' or run['status']!='completed':continue
        folder=root/'datasets/agent-data'/run['id'];manifest=read(folder/'result.json')
        if manifest and manifest.get('target'):
            result.append({'id':run['id'],'name':run['config'].get('name') or run['config'].get('dataset_id') or run['id'],
                           'target':manifest['target'],'counts':manifest.get('counts',{}),'train_path':manifest.get('train_path',''),
                           'validation_path':manifest.get('validation_path',''),'source':public(manifest.get('source')),
                           'evaluation_only':manifest.get('evaluation_only',False),'raw_only':manifest.get('raw_only',False)})
    return result
