"""Diffusion Studio: catalog, data/resource preflight, owned jobs and artifacts."""
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import Literal
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field,model_validator
from backend.paths import get_project_root,safe_id,atomic_json,runtime_pythonpath
from backend.services import processes
from backend.services.diffusion.catalog import MODELS,model_info

router=APIRouter()
PROJECT_ROOT=get_project_root(Path(__file__).resolve().parents[2]/'models-at-home')
WORKER=Path(__file__).resolve().parents[1]/'services/diffusion/worker.py'

class DiffusionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    model_id:str='native_ddpm'
    operation:Literal['train','generate']='generate'
    native_size:Literal['nano','tiny','small']='tiny'
    noise_schedule:Literal['linear','cosine']='linear'
    model_path:str=Field(default='',max_length=2000)
    adapter_path:str=Field(default='',max_length=2000)
    dataset_path:str=Field(default='',max_length=2000)
    validation_path:str=Field(default='',max_length=2000)
    eval_every:int=Field(default=50,ge=1,le=100000)
    prompt:str=Field(default='',max_length=16000)
    device:Literal['auto','cpu','cuda']='auto'
    gpu_ids:list[int]=Field(default_factory=list,max_length=1)
    image_size:int=Field(default=32,ge=16,le=1024,multiple_of=8)
    seq_len:int=Field(default=128,ge=16,le=512)
    batch_size:int=Field(default=2,ge=1,le=32)
    max_steps:int=Field(default=100,ge=1,le=100000)
    save_every:int=Field(default=50,ge=1,le=100000)
    learning_rate:float=Field(default=.0001,gt=0,le=.01)
    tuning_method:Literal['full','lora']='full'
    sampling_steps:int=Field(default=20,ge=1,le=200)
    max_new_tokens:int=Field(default=32,ge=1,le=256)
    temperature:float=Field(default=0.,ge=0,le=2)
    guidance_scale:float=Field(default=7.5,ge=0,le=30)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    cpu_offload:bool=True
    allow_model_code:bool=False
    resume_from_checkpoint:str=Field(default='',max_length=2000)

    @model_validator(mode='after')
    def coherent(self):
        info=model_info(self.model_id)
        if self.operation=='train' and self.tuning_method not in info['methods']:raise ValueError('This model does not support the selected training method')
        if self.operation=='train' and self.validation_path and info['repo_id']:raise ValueError('Held-out validation is currently supported for native models only')
        if any(gpu<0 for gpu in self.gpu_ids):raise ValueError('GPU id must be nonnegative')
        if info['family']=='native_ddpm' and self.image_size>128:raise ValueError('Native DDPM supports image sizes up to 128')
        if info['kind']=='text' and self.max_new_tokens>=self.seq_len:raise ValueError('Generated tokens must leave room for the prompt')
        if self.operation=='generate' and info['repo_id'] and not self.prompt.strip():raise ValueError('A generation prompt is required')
        return self


def python_command(c):
    from backend.services.runtime_environment import python_command as runtime_python
    return runtime_python('MAH_DIFFUSION_PYTHON')



def normalize(req):
    c=req.model_dump()
    for key in ('dataset_path','validation_path','model_path','adapter_path','resume_from_checkpoint'):
        if c[key]:
            path=Path(c[key]).expanduser();c[key]=str((path if path.is_absolute() else PROJECT_ROOT/path).resolve())
    return c


def environment(c):
    env=dict(os.environ,PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH','')),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if c['device']=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    elif c['gpu_ids']:env['CUDA_VISIBLE_DEVICES']=str(c['gpu_ids'][0])
    return env


def resources(c):
    import psutil
    import torch
    info=model_info(c['model_id'])
    if not info['repo_id'] and c['operation']=='generate' and c.get('model_path'):
        meta=Path(c['model_path'])/'diffusion.json'
        if meta.is_file() and (meta.parent/'model.safetensors').is_file():
            saved=json.loads(meta.read_text())
            if saved.get('model_id')!=c['model_id']:raise ValueError('Export belongs to another diffusion architecture')
            config=saved.get('config')
            if not isinstance(config,dict) or 'image_size' not in config:raise ValueError('Incomplete native export configuration')
            if config.get('native_size','tiny') not in ('nano','tiny','small'):raise ValueError('Unknown native architecture size in export')
            c={**c,'native_size':config.get('native_size','tiny'),'image_size':config['image_size']}
    free=psutil.virtual_memory().available/2**30
    gpu=c['device']!='cpu' and torch.cuda.is_available();gpu_free=None;reasons=[]
    if c['device']=='cuda' and not gpu:reasons.append('Selected API runtime has no CUDA')
    if gpu:
        index=(c['gpu_ids'] or [0])[0]
        if index>=torch.cuda.device_count():raise ValueError('GPU index is unavailable')
        gpu_free=torch.cuda.mem_get_info(index)[0]/2**30
    if not info['repo_id']:
        from backend.services.diffusion.models import native_parameters
        parameters=native_parameters(c)
    else:parameters=info['parameters']
    train=c['operation']=='train';lora=train and c['tuning_method']=='lora'
    weight_bytes=4 if train or not gpu else 2
    floor=parameters*((2.6 if gpu and info['kind']=='text' else 4.6) if lora else 16 if train else weight_bytes)/2**30
    activation=(.35+(c['batch_size'] if train else 1)*(c['image_size']/512)**2*(4 if train else 1.5)) if info['kind']=='image' and info['repo_id'] else .25+c['batch_size']*c['seq_len']/512*.3
    if info['kind']=='image' and not info['repo_id']:
        from backend.services.diffusion.models import NATIVE_SIZES
        width=NATIVE_SIZES[c.get('native_size','tiny')]['image_width']
        activation=.25+(c['batch_size'] if train else 1)*(c['image_size']/32)**2*(width/32)*(.004 if c['model_id']=='native_unet' else .001)
    if info['kind']=='text' and not info['repo_id']:
        from backend.services.diffusion.models import NATIVE_SIZES
        spec=NATIVE_SIZES[c.get('native_size','tiny')]
        b=c['batch_size'] if train else 1
        t=c['seq_len'] if train else min(c['seq_len'],1+len(c['prompt'].encode('utf-8'))+c['max_new_tokens'])
        activation=.25+b*t*spec['text_width']*spec['text_layers']*4*20/2**30+b*4*t*t*4*spec['text_layers']*2/2**30
    if info['kind']=='text' and info['repo_id']:activation+=c['batch_size']*c['seq_len']*info.get('mask_id',126336)*4/2**30+1.
    estimate=floor+activation
    offload=not train and gpu and c['cpu_offload'] and info['kind']=='image' and bool(info['repo_id'])
    gpu_need=min(estimate,5.+activation) if offload else estimate
    ram_need=(parameters*weight_bytes/2**30+2) if offload or not gpu else 2.+parameters*weight_bytes/2**30
    available=gpu_free if gpu else free
    required=gpu_need if gpu else estimate
    if required>available*.85:reasons.append('Estimated model/optimizer/activation memory exceeds the available budget; reduce batch/sequence/image size or use another device')
    if offload and ram_need>free*.85:reasons.append('Not enough host RAM for CPU offload')
    disk=(parameters*(.6 if lora else 20 if train else 0)/2**30)*max(1,(c['max_steps']//c['save_every']+1) if train else 1)+.2
    PROJECT_ROOT.mkdir(parents=True,exist_ok=True)
    disk_free=shutil.disk_usage(PROJECT_ROOT).free/2**30
    if disk>disk_free:reasons.append('Not enough disk space for model exports and checkpoints')
    return dict(device='cuda' if gpu else 'cpu',gpu_name=torch.cuda.get_device_name(index) if gpu else None,free_ram_gib=round(free,2),free_vram_gib=round(gpu_free,2) if gpu_free is not None else None,
        estimated_memory_gib=[round(required,2),round(required*1.5,2)],disk_gib=round(disk,2),disk_free_gib=round(disk_free,2),
        parameters=parameters,from_scratch=not bool(info['repo_id']),blocked=bool(reasons),reasons=reasons,note='Heuristic, not an OOM guarantee. Runtime ETA is reported after actual optimizer steps; no fabricated training-time estimate.')

@router.get('/catalog')
def catalog():return {'models':MODELS}


def check(c):
    report=resources(c)
    if report['blocked']:return dict(ready=False,checks=report['reasons'],resources=report)
    with tempfile.TemporaryDirectory(prefix='mah-diffusion-probe-') as folder:
        config=Path(folder)/'config.json';atomic_json(config,{**c,'output_dir':folder,'metrics_path':str(Path(folder)/'metrics.json')})
        result=subprocess.run([python_command(c),str(WORKER),'--config',str(config),'--probe'],cwd=PROJECT_ROOT,env=environment(c),capture_output=True,text=True,timeout=90)
    if result.returncode:return dict(ready=False,checks=[result.stderr[-2000:] or 'Diffusion runtime probe failed'],resources=report)
    return {**json.loads(result.stdout),'resources':report}

@router.post('/preflight')
def preflight(req:DiffusionRequest):
    try:return check(normalize(req))
    except (ValueError,OSError,subprocess.TimeoutExpired) as exc:raise HTTPException(400,str(exc)) from exc

@router.post('/jobs')
def start(req:DiffusionRequest):
    try:
        c=normalize(req);report=check(c)
        if not report['ready']:raise HTTPException(400,report['checks'])
        run_id='diffusion_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        run=PROJECT_ROOT/'.runs'/run_id;run.mkdir(parents=True)
        output=PROJECT_ROOT/'out'/run_id
        config={**c,'stage':'diffusion','output_dir':str(output),'metrics_path':str(run/'metrics.json')}
        atomic_json(run/'config.json',config);atomic_json(run/'metrics.json',dict(status='initializing',stage='diffusion'))
        processes.launch(run,[python_command(c),str(WORKER),'--config',str(run/'config.json')],cwd=PROJECT_ROOT,env=environment(c))
        return {'run_id':run_id}
    except (ValueError,OSError,subprocess.TimeoutExpired) as exc:raise HTTPException(400,str(exc)) from exc


def job(run_id):
    run=safe_id(PROJECT_ROOT/'.runs',run_id)
    if not (run/'config.json').is_file():raise HTTPException(404,'Diffusion job not found')
    config=json.loads((run/'config.json').read_text())
    if config.get('stage')!='diffusion':raise HTTPException(400,'Not a diffusion job')
    return run,config

@router.get('/jobs')
def jobs():
    runs=[]
    for file in sorted((PROJECT_ROOT/'.runs').glob('diffusion_*/config.json'),reverse=True):
        try:runs.append(status(file.parent.name))
        except (OSError,ValueError,HTTPException):continue
    return {'runs':runs[:100]}

@router.get('/jobs/{run_id}')
def status(run_id:str):
    run,config=job(run_id)
    metrics=json.loads((run/'metrics.json').read_text()) if (run/'metrics.json').exists() else {}
    output=PROJECT_ROOT/'out'/run_id;result=json.loads((output/'result.json').read_text()) if (output/'result.json').is_file() else None
    return dict(run_id=run_id,config={k:v for k,v in config.items() if k not in ('metrics_path',)},metrics=metrics,result=result,
        checkpoints=[str(path) for path in sorted((path for path in output.glob('checkpoint-*') if path.name.rsplit('-',1)[-1].isdigit()),key=lambda path:int(path.name.rsplit('-',1)[-1])) if (path/'diffusion.json').is_file()],running=processes.is_running(run))

@router.post('/jobs/{run_id}/stop')
def stop(run_id:str):
    run,_=job(run_id);processes.stop(run);return {'success':True}

@router.get('/jobs/{run_id}/image')
def image(run_id:str):
    job(run_id);path=PROJECT_ROOT/'out'/run_id/'generated.png'
    if not path.is_file():raise HTTPException(404,'No image generated yet')
    return FileResponse(path,media_type='image/png')

@router.post('/examples')
def examples():
    from PIL import Image,ImageDraw
    folder=PROJECT_ROOT/'datasets'/'diffusion-demo';folder.mkdir(parents=True,exist_ok=True)
    for index in range(12):
        image=Image.new('RGB',(32,32),'white');ImageDraw.Draw(image).rectangle((index+2,8,index+14,22),fill='red');image.save(folder/f'{index}.png')
    image_data=folder/'images.jsonl';image_data.write_text(''.join(json.dumps({'image':f'{index}.png','caption':'a red square on white background'})+'\n' for index in range(8)))
    text_data=folder/'text.jsonl';text_data.write_text(''.join(json.dumps({'prompt':'Color: ', 'response':'red square'})+'\n' for _ in range(16)))
    image_validation=folder/'images-validation.jsonl';image_validation.write_text(''.join(json.dumps({'image':f'{index}.png','caption':'a red square on white background'})+'\n' for index in range(8,12)))
    text_validation=folder/'text-validation.jsonl';text_validation.write_text(json.dumps({'prompt':'Color of the square: ', 'response':'red square'})+'\n')
    return dict(image_dataset=str(image_data),text_dataset=str(text_data),image_validation=str(image_validation),text_validation=str(text_validation),note='Synthetic mechanics demo; not a quality benchmark')
