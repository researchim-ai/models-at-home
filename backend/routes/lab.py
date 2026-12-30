"""Unified research workspace: experiments, evaluation, data, models and scheduling."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
from typing import Literal
import uuid
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field,model_validator
from backend.paths import get_project_root,safe_id,atomic_json,runtime_pythonpath
from backend.services import processes
from backend.services.lab import inventory,queue,registry
from backend.services.lab.agent_pipeline import AgentPlan

router=APIRouter();PROJECT_ROOT=get_project_root(Path(__file__).resolve().parents[2]/'models-at-home');_lock=threading.RLock()
WORKER=Path(__file__).resolve().parents[1]/'services/lab/worker.py'

class Strict(BaseModel):model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
class Endpoint(Strict):
    url:str=Field(max_length=2000)
    model:str=Field(min_length=1,max_length=200)
    @model_validator(mode='after')
    def valid(self):
        from backend.services.environments.research_runtime import policy_url
        policy_url(self.url)
        if not self.model.strip():raise ValueError('Model name is required')
        return self

class EvaluationRequest(Strict):
    mode:Literal['predictions','endpoint','local','perplexity']='predictions'
    modality:Literal['text','vlm','image','action','world']='text'
    name:str=Field(default='Evaluation',min_length=1,max_length=100)
    dataset_path:str=Field(min_length=1,max_length=2000)
    model_path:str=Field(default='demo',max_length=2000)
    endpoint_a:Endpoint|None=None
    endpoint_b:Endpoint|None=None
    device:Literal['cpu','cuda']='cpu'
    limit:int=Field(default=20,ge=1,le=1000)
    max_new_tokens:int=Field(default=64,ge=1,le=256)
    context_tokens:int=Field(default=512,ge=8,le=2048)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    timeout_seconds:int=Field(default=600,ge=10,le=7200)
    max_export_mb:int=Field(default=64,ge=1,le=1024)
    @model_validator(mode='after')
    def coherent(self):
        if self.mode=='endpoint' and self.endpoint_a is None:raise ValueError('Configure endpoint A')
        if self.mode!='endpoint' and (self.endpoint_a or self.endpoint_b):raise ValueError('Endpoints are used only in endpoint evaluation mode')
        if self.modality in ('image','action','world') and self.mode!='predictions':raise ValueError('This modality evaluates paired predictions; generate them in its Studio first')
        if self.modality=='vlm' and self.mode in ('local','perplexity'):raise ValueError('Use an image-capable endpoint or saved predictions for VLM')
        if self.mode=='perplexity' and self.modality!='text':raise ValueError('Perplexity uses explicit text data')
        return self

class InterpretRequest(Strict):
    name:str=Field(default='Intervention',max_length=100)
    model_path:str=Field(default='demo',max_length=2000)
    device:Literal['cpu','cuda']='cpu'
    module:str=Field(default='',max_length=300)
    clean_prompt:str=Field(default='The cat is red.',min_length=1,max_length=8000)
    corrupt_prompt:str=Field(default='The dog is red.',min_length=1,max_length=8000)
    context_tokens:int=Field(default=128,ge=2,le=512)
    position:int=Field(default=-1,ge=-512,le=511)
    call_index:int=Field(default=0,ge=0,le=127)
    target_token_id:int|None=Field(default=None,ge=0,le=1000000)
    seed:int=Field(default=42,ge=0,le=2**32-1)

class AuditRequest(Strict):
    name:str=Field(default='Dataset audit',max_length=100)
    train_path:str=Field(min_length=1,max_length=2000)
    validation_path:str=Field(default='',max_length=2000)
    max_records:int=Field(default=10000,ge=1,le=100000)
    max_export_mb:int=Field(default=64,ge=1,le=1024)

class RowEdit(Strict):
    split:Literal['train','validation']='train'
    index:int=Field(ge=0,le=200000)
    record:dict|None

class VersionRequest(Strict):
    name:str=Field(default='Dataset version',min_length=1,max_length=100)
    source_run:str=Field(pattern=r'^[A-Za-z0-9_-]+$',max_length=128)
    edits:list[RowEdit]=Field(default_factory=list,max_length=1000)
    max_export_mb:int=Field(default=512,ge=16,le=2048)

class MixRequest(Strict):
    name:str=Field(default='Weighted dataset',min_length=1,max_length=100)
    source_runs:list[str]=Field(min_length=2,max_length=30)
    source_weights:dict[str,float]
    train_samples:int=Field(default=1000,ge=1,le=50000)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    max_export_mb:int=Field(default=512,ge=16,le=2048)
    @model_validator(mode='after')
    def valid(self):
        if len(set(self.source_runs))!=len(self.source_runs) or set(self.source_weights)!=set(self.source_runs):raise ValueError('Set one positive weight for every unique source')
        if any(v<=0 for v in self.source_weights.values()):raise ValueError('Source weights must be positive')
        return self


def local(value,file=True):
    path=Path(value).expanduser();path=(path if path.is_absolute() else PROJECT_ROOT/path).resolve()
    if not path.exists() or (file and not path.is_file()):raise ValueError('Local input does not exist: '+str(path))
    return str(path)


def launch(task,c):
    with _lock:
        if sum(processes.is_running(p.parent) for p in (PROJECT_ROOT/'.runs').glob('*/config.json'))>=4:raise ValueError('At most four active Studio jobs; use the queue')
        dataset=task in ('data_version','data_mix')
        identifier=('agentdata_' if dataset else 'lab_')+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        run=PROJECT_ROOT/'.runs'/identifier;run.mkdir(parents=True)
        output=PROJECT_ROOT/'datasets/agent-data'/identifier if dataset else run/'artifacts'
        output.mkdir(parents=True)
        config={**c,'stage':'environment_data' if dataset else 'lab_'+task,'task':task,'workspace_root':str(PROJECT_ROOT),'output_dir':str(output),'metrics_path':str(run/'metrics.json')}
        atomic_json(run/'config.json',config);atomic_json(run/'metrics.json',{'status':'initializing','stage':config['stage']})
        python=os.environ.get('MAH_LAB_PYTHON',sys.executable)
        processes.launch(run,[python,'-m','backend.services.lab.worker','--config',str(run/'config.json')],cwd=PROJECT_ROOT,
                         env=dict(os.environ,PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH','')),OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false'))
        return {'run_id':identifier}


def checked(action):
    try:return action()
    except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error


@router.get('/inventory')
def catalog():return checked(lambda:{'experiments':inventory.experiments(PROJECT_ROOT),'models':inventory.models(PROJECT_ROOT),'datasets':inventory.dataset_catalog(PROJECT_ROOT)})

@router.get('/experiments/{run_id}')
def experiment(run_id:str):return checked(lambda:inventory.experiment(PROJECT_ROOT,run_id))

class Tags(Strict):tags:list[str]=Field(max_length=20)
@router.put('/experiments/{run_id}/tags')
def tags(run_id:str,req:Tags):
    def update():
        inventory.experiment(PROJECT_ROOT,run_id)
        if any(not tag.strip() or len(tag)>60 for tag in req.tags):raise ValueError('Tags must contain 1–60 characters')
        atomic_json(safe_id(PROJECT_ROOT/'.runs',run_id)/'lab-tags.json',list(dict.fromkeys(req.tags)));return {'success':True}
    return checked(update)

@router.get('/experiments/{run_id}/report')
def report(run_id:str):
    def result():
        value=inventory.experiment(PROJECT_ROOT,run_id);path=safe_id(PROJECT_ROOT/'.runs',run_id)/'lab-report.json';atomic_json(path,value)
        return FileResponse(path,filename=run_id+'-report.json',media_type='application/json')
    return checked(result)

@router.post('/evaluation')
def start_evaluation(req:EvaluationRequest):
    def start():
        c=req.model_dump();c['dataset_path']=local(c['dataset_path'])
        if c['mode'] in ('local','perplexity') and c['model_path']!='demo':c['model_path']=local(c['model_path'],False)
        return launch('evaluation',c)
    return checked(start)

@router.post('/interpretability')
def start_interpretability(req:InterpretRequest):
    def start():
        c=req.model_dump()
        if c['model_path']!='demo':c['model_path']=local(c['model_path'],False)
        return launch('interpretability',c)
    return checked(start)

@router.post('/data/audit')
def start_audit(req:AuditRequest):
    def start():
        c=req.model_dump();c['train_path']=local(c['train_path']);c['validation_path']=local(c['validation_path']) if c['validation_path'] else ''
        return launch('data_audit',c)
    return checked(start)

@router.post('/data/versions')
def start_version(req:VersionRequest):
    def start():
        from backend.services.environments.library import owned_dataset
        owned_dataset(PROJECT_ROOT,req.source_run)
        if len(req.model_dump_json().encode())>2*2**20:raise ValueError('Edits exceed 2 MiB; create smaller versions')
        return launch('data_version',{**req.model_dump(),'mode':'merge'})
    return checked(start)

@router.post('/data/mix')
def start_mix(req:MixRequest):
    def start():
        from backend.services.environments.library import owned_dataset
        targets={owned_dataset(PROJECT_ROOT,identifier)[1]['target'] for identifier in req.source_runs}
        if len(targets)!=1:raise ValueError('Mix sources must have the same data format')
        return launch('data_mix',{**req.model_dump(),'mode':'merge','split_policy':'preserve','validation_fraction':0})
    return checked(start)

@router.get('/jobs/{run_id}')
def job(run_id:str):
    def result():
        run=safe_id(PROJECT_ROOT/'.runs',run_id);config=inventory.read(run/'config.json')
        if config.get('task') not in ('evaluation','interpretability','data_audit','data_version','data_mix','model_export','benchmarking','benchmark_setup','benchmark_sandbox','agent_benchmark','agent_benchmark_setup'):raise ValueError('Not a laboratory job')
        output=PROJECT_ROOT/'datasets/agent-data'/run_id if config['task'] in ('data_version','data_mix') else run/'artifacts'
        return {'run_id':run_id,'config':inventory.public(config),'metrics':inventory.read(run/'metrics.json'),'result':inventory.public(inventory.read(output/'result.json',None)) or None,'running':processes.is_running(run)}
    return checked(result)

@router.post('/jobs/{run_id}/stop')
def stop_job(run_id:str):
    job(run_id);processes.stop(safe_id(PROJECT_ROOT/'.runs',run_id));return {'success':True}

@router.get('/jobs/{run_id}/download')
def download(run_id:str,artifact:Literal['result','records','archive','traces']='result'):
    def result():
        value=job(run_id);config=value['config'];folder=PROJECT_ROOT/'datasets/agent-data'/run_id if config['task'] in ('data_version','data_mix') else PROJECT_ROOT/'.runs'/run_id/'artifacts'
        if artifact=='archive' and value['metrics'].get('status')!='completed':raise ValueError('Wait for the archive job to complete')
        path=folder/{'result':'result.json','records':'records.jsonl','archive':'model.zip','traces':'traces.jsonl'}[artifact]
        if not path.is_file():raise ValueError('Artifact is not available')
        return FileResponse(path,filename=run_id+'-'+path.name)
    return checked(result)

@router.get('/models/trash')
def trash_entries():return {'entries':registry.entries(PROJECT_ROOT)}
@router.post('/models/{model_id}/trash')
def trash_model(model_id:str):return checked(lambda:registry.trash(PROJECT_ROOT,model_id))
@router.post('/models/trash/{trash_id}/restore')
def restore_model(trash_id:str):return checked(lambda:registry.restore(PROJECT_ROOT,trash_id))
class PurgeRequest(Strict):confirmation:str
@router.post('/models/trash/{trash_id}/purge')
def purge_model(trash_id:str,req:PurgeRequest):return checked(lambda:registry.purge(PROJECT_ROOT,trash_id,req.confirmation))
@router.post('/models/{model_id}/export')
def export_model(model_id:str):return checked(lambda:launch('model_export',{'model_id':inventory.get_model(PROJECT_ROOT,model_id)['id'],'name':'Model export'}))

QueueKind=Literal['llm','vlm','vla','diffusion','environment','evaluation','interpretability','data_audit','world','data_mix','data_version','benchmarking','agent_benchmark']
class QueueRequest(Strict):
    kind:QueueKind
    payload:dict
    name:str=Field(default='Queued task',min_length=1,max_length=100)
    priority:int=Field(default=0,ge=-100,le=100)
    resource:Literal['cpu','cuda']='cpu'
    memory_gib:float=Field(default=1,gt=0,le=1024)
class QueueControl(Strict):enabled:bool
class QueueAction(Strict):
    operation:Literal['cancel','retry','priority','archive']
    priority:int=Field(default=0,ge=-100,le=100)
@router.post('/agent-pipeline')
def agent_pipeline(req:AgentPlan):
    from backend.services.lab.agent_pipeline import submit
    return checked(lambda:submit(PROJECT_ROOT,req))


@router.get('/queue')
def queue_status():return checked(lambda:{**inventory.public(queue.state(PROJECT_ROOT)),'resources':queue.resources()})
@router.post('/queue')
def enqueue(req:QueueRequest):return checked(lambda:queue.enqueue(PROJECT_ROOT,**req.model_dump()))
@router.put('/queue')
def queue_control(req:QueueControl):
    with queue.lock(PROJECT_ROOT):
        value=queue.state(PROJECT_ROOT);value['enabled']=req.enabled;queue.write(PROJECT_ROOT,value)
    # Tests/embedded APIs without lifespan can opt in by enabling the queue explicitly.
    queue.start_scheduler(PROJECT_ROOT)
    return {'enabled':req.enabled}
@router.post('/queue/{identifier}')
def queue_action(identifier:str,req:QueueAction):return checked(lambda:queue.change(PROJECT_ROOT,identifier,req.operation,req.priority))


@router.get('/queue/template/{run_id}')
def queue_template(run_id:str):
    def result():
        value=inventory.experiment(PROJECT_ROOT,run_id);c=inventory.read(safe_id(PROJECT_ROOT/'.runs',run_id)/'config.json')
        kind=c.get('task') if c.get('task') in ('data_mix','data_version') else inventory.kind(c,run_id)
        if c.get('stage')=='world_foundation':raise ValueError('Repeat foundation generation from World Models so conditioning inputs are supplied explicitly')
        if kind not in ('llm','vlm','vla','diffusion','world','environment','evaluation','interpretability','data_audit','data_mix','data_version','benchmarking','agent_benchmark'):raise ValueError('This runner is not supported by the serial queue')
        cls,_=queue.adapter(kind);payload={key:value for key,value in c.items() if key in cls.model_fields}
        if 'output_dir' in payload:payload['output_dir']='out'
        for key in ('resume_from_checkpoint','resumed_from_run'):
            if key in payload:payload[key]=''
        resource='cuda' if kind=='llm' or payload.get('device') in ('auto','cuda') else 'cpu'
        return {'kind':kind,'payload':inventory.public(payload),'resource':resource}
    return checked(result)


@router.get('/jobs/{run_id}/images/{index}/{side}')
def evaluation_image(run_id:str,index:int,side:Literal['prediction','reference']):
    def result():
        if not 0<=index<20:raise ValueError('Preview index must be in 0..19')
        run=safe_id(PROJECT_ROOT/'.runs',run_id)
        if inventory.read(run/'config.json').get('task')!='evaluation':raise ValueError('Not an evaluation run')
        path=run/'artifacts/previews'/(str(index)+'-'+side+'.png')
        if not path.is_file() or path.is_symlink():raise ValueError('Image preview is unavailable')
        return FileResponse(path,media_type='image/png')
    return checked(result)

# Benchmark suites use upstream task definitions, not the ad-hoc evaluation format.
class BenchmarkRequest(Strict):
    name:str=Field(default='Benchmark suite',min_length=1,max_length=100)
    model_path:str=Field(default='',max_length=2000)
    model_repo_id:str=Field(default='',max_length=200)
    model_revision:str=Field(default='main',max_length=200)
    max_trace_mb:int=Field(default=128,ge=16,le=512)
    tasks:list[str]=Field(min_length=1,max_length=128)
    device:Literal['cpu','cuda']='cpu'
    limit:int|None=Field(default=25,ge=1,le=10000)
    num_fewshot:int|None=Field(default=None,ge=0,le=25)
    apply_chat_template:bool=False
    batch_size:int=Field(default=1,ge=1,le=16)
    context_tokens:int=Field(default=2048,ge=32,le=262144)
    max_new_tokens:int=Field(default=512,ge=16,le=65536)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    timeout_seconds:int=Field(default=7200,ge=60,le=86400)
    log_samples:bool=True
    generation_policy:Literal['controlled','task']='controlled'
    sampling:Literal['greedy','sample']='greedy'
    temperature:float=Field(default=.6,gt=0,le=2)
    top_p:float=Field(default=.95,gt=0,le=1)
    overflow_policy:Literal['error','allow_truncation']='error'
    think_end_token:str=Field(default='',max_length=100)
    code_start_date:str=Field(default='',pattern=r'^$|^\d{4}-\d{2}-\d{2}$')
    code_end_date:str=Field(default='',pattern=r'^$|^\d{4}-\d{2}-\d{2}$')
    max_export_mb:int=Field(default=128,ge=16,le=512)
    @model_validator(mode='after')
    def valid(self):
        from backend.services.benchmarking.catalog import TASKS
        if len(set(self.tasks))!=len(self.tasks) or any(task not in TASKS for task in self.tasks):raise ValueError('Choose unique benchmarks from the catalog')
        for key in self.tasks:
            if TASKS[key].get('zero_shot_only') and (self.num_fewshot or 0)>0:raise ValueError('This suite contains zero-shot-only tasks; using test data as few-shot would leak answers')
        from datetime import date
        for value in (self.code_start_date,self.code_end_date):
            if value:date.fromisoformat(value)
        if self.code_start_date and self.code_end_date and self.code_start_date>self.code_end_date:raise ValueError('Start date must precede end date')
        if not self.model_path and not self.model_repo_id:raise ValueError('Choose a local model or a Hugging Face model repository')
        if self.model_repo_id:
            from huggingface_hub.utils import validate_repo_id
            validate_repo_id(self.model_repo_id)
        if self.model_path=='demo':raise ValueError('Benchmarking requires an actual local model; the teaching demo is not a benchmark model')
        if self.max_new_tokens>=self.context_tokens:raise ValueError('Generation budget must be smaller than the context limit')
        return self


def benchmark_config(req):
    c=req.model_dump()
    if c.get('model_repo_id'):
        from backend.services.benchmarking.models import inspect
        metadata=inspect(c['model_repo_id'],c['model_revision']);c.update(model_path='',model_revision=metadata['revision'],_model_metadata=metadata)
        return c
    c['model_path']=local(c['model_path'],False);folder=Path(c['model_path'])
    if (folder/'adapter_config.json').is_file():
        from backend.services.benchmarking.adapters import local_base
        folder = local_base(PROJECT_ROOT, folder)
        c['_adapter_base'] = str(folder)
    if not (folder/'config.json').is_file():raise ValueError('Choose a full Hugging Face causal LM or a Studio text LoRA adapter')
    if not any(f.stat().st_size for pattern in ('*.safetensors','pytorch_model*.bin') for f in folder.glob(pattern)):raise ValueError('No full local model weights found; download or export a full checkpoint first')
    model_config=json.loads((folder/'config.json').read_text())
    if 'vision_config' in model_config or model_config.get('is_encoder_decoder') or any('ConditionalGeneration' in a for a in model_config.get('architectures',[])):
        raise ValueError('This runner supports text causal LMs. Evaluate multimodal predictions in Evaluation Lab.')
    return c


@router.get('/benchmarking/catalog')
def benchmark_catalog():
    from backend.services.benchmarking.catalog import TASKS,PRESETS,VERSION,REQUIREMENT,CATEGORIES
    from backend.services.benchmarking.runtime import runtime
    from backend.services.benchmarking import code_sandbox
    from backend.services.benchmarking.models import PRESETS as MODEL_PRESETS
    from backend.services.benchmarking.frontier import LANDSCAPE
    return {'landscape':LANDSCAPE,'landscape_checked_at':'2026-11-27','model_presets':MODEL_PRESETS,'categories':CATEGORIES,'code_sandbox':code_sandbox.status(),'tasks':list(TASKS.values()),'presets':PRESETS,'runtime':runtime(),'required_version':VERSION,'requirement':REQUIREMENT}


@router.post('/benchmarking/preflight')
def benchmark_preflight(req:BenchmarkRequest):
    def action():
        from backend.services.benchmarking.runtime import runtime,estimate,restricted_tasks
        c=benchmark_config(req)
        rt=runtime(probe_memory=True) if c['device']=='cuda' else runtime()
        if c.get('_model_metadata'):
            from backend.services.benchmarking.runtime import estimate_remote
            memory=estimate_remote(c['_model_metadata'],c['device'],c['context_tokens'],c['batch_size'],rt.get('cuda_free_gib'));native=c['_model_metadata']['config']
        else:
            base = c.get('_adapter_base', c['model_path'])
            memory=estimate(base,c['device'],c['context_tokens'],c['batch_size'],rt.get('cuda_free_gib'))
            native=json.loads((Path(base)/'config.json').read_text())
            if '_adapter_base' in c:
                size=(Path(c['model_path'])/'adapter_model.safetensors').stat().st_size
                memory['weight_bytes']+=size
                memory['estimated_memory_gib']+=round(2.5*size/2**30,3)
                memory['appears_to_fit']=memory['estimated_memory_gib']<memory['free_memory_gib']
        maximum=native.get('max_position_embeddings',native.get('n_positions'))
        from backend.services.benchmarking.catalog import TASKS
        from backend.services.benchmarking.protocol import violations
        from backend.services.benchmarking import code_sandbox
        issues=violations(c)
        restricted=restricted_tasks(c['tasks'])
        for repo in dict.fromkeys(TASKS[key]['gated_repo'] for key in restricted):
            issues.append(f'Access denied: {repo}')
        if any(TASKS[t]['engine']=='code_sandbox' for t in c['tasks']) and not code_sandbox.status()['ready']:issues.append('Build the benchmark code sandbox before running coding tasks')
        extras=rt.get('extensions',{})
        if any(TASKS[t]['engine']=='code_sandbox' for t in c['tasks']) and not extras.get('evalplus'):issues.append('Install modern benchmark extensions (EvalPlus data/sanitizer)')
        if any(TASKS[t]['engine'] in ('math_verify','matharena') for t in c['tasks']) and not extras.get('math_verify'):issues.append('Install modern benchmark extensions (Math-Verify)')
        if 'ifbench' in c['tasks'] and not extras.get('ifbench'):issues.append('Install the modern benchmark extensions (IFBench)')
        context_ok=not isinstance(maximum,int) or c['context_tokens']<=maximum
        return {'restricted_tasks':restricted,'protocol_issues':issues,'ready':not issues and rt['ready'] and memory['appears_to_fit'] and context_ok and (c['device']=='cpu' or rt.get('cuda_available',False)),'runtime':rt,'memory':memory,'context_ok':context_ok,'native_context':maximum,
                'scope':'full' if c['limit'] is None else 'subset','limit_per_leaf_task':c['limit'],
                'downloads':'Benchmark datasets are fetched by the harness into the Hugging Face cache. Dataset access, available disk space and task-specific resources are checked when each task loads.'}
    return checked(action)


@router.post('/benchmarking/start')
def start_benchmark(req:BenchmarkRequest):
    def action():
        from backend.services.benchmarking.runtime import runtime
        c=benchmark_config(req);rt=runtime()
        if not rt['ready']:raise ValueError(rt['detail'])
        return launch('benchmarking',c)
    return checked(action)


@router.post('/benchmarking/install')
def install_benchmark():return checked(lambda:launch('benchmark_setup',{'name':'Install benchmark harness','timeout_seconds':1800}))


@router.get('/benchmarking/history')
def benchmark_history():
    rows=[]
    for run in inventory.experiments(PROJECT_ROOT):
        if run['kind']!='benchmarking':continue
        result=inventory.read(PROJECT_ROOT/'.runs'/run['id']/'artifacts/result.json')
        rows.append({'id':run['id'],'name':run['name'],'created_at':run['created_at'],'status':run['status'],'running':run['running'],
                     'model_path':run['config'].get('model_path'),'protocol':result.get('protocol',{}),'protocol_sha256':result.get('protocol_sha256'),
                     'partial_run':result.get('partial_run',True),'result_status':result.get('status'),'rows':result.get('rows',[])})
    return {'runs':rows}


@router.get('/benchmarking/{run_id}/raw/{benchmark}')
def benchmark_raw(run_id:str,benchmark:str):
    def action():
        from backend.services.benchmarking.catalog import TASKS
        value=job(run_id)
        if value['config'].get('task')!='benchmarking' or benchmark not in TASKS:raise ValueError('Unknown benchmark artifact')
        path=safe_id(PROJECT_ROOT/'.runs',run_id)/'artifacts'/(benchmark+'-harness.json')
        if not path.is_file() or path.is_symlink():raise ValueError('The original harness report is not available yet')
        return FileResponse(path,filename=run_id+'-'+benchmark+'-harness.json')
    return checked(action)


@router.post('/benchmarking/sandbox')
def build_benchmark_sandbox():return checked(lambda:launch('benchmark_sandbox',{'name':'Build isolated benchmark scorer','timeout_seconds':3600}))


def benchmark_trace_folder(run_id):
    if run_id.startswith('workflow_'):
        from backend.routes.workflows import locate, read
        folder = locate(run_id.removeprefix('workflow_'))
        if not read(folder/'job.json')['plan'].get('benchmark'):
            raise ValueError('This workflow has no benchmark')
        return safe_id(folder, 'benchmark')
    folder=safe_id(PROJECT_ROOT/'.runs',run_id)
    if inventory.read(folder/'config.json').get('task') not in ('benchmarking','agent_benchmark'):raise ValueError('Not a benchmark job')
    return folder/'artifacts'


@router.get('/benchmarking/{run_id}/traces')
def benchmark_traces(run_id:str,cursor:int=0,limit:int=25,task:str='',event:str='',q:str='',outcome:str=''):
    def action():
        from backend.services.benchmarking.traces import page
        if cursor<0 or not 1<=limit<=100 or len(q)>200 or len(task)>200:raise ValueError('Invalid trace page parameters')
        return page(benchmark_trace_folder(run_id),cursor,limit,task,event,q,outcome)
    return checked(action)


@router.get('/benchmarking/{run_id}/trace-record')
def benchmark_trace_record(run_id:str,offset:int):
    from backend.services.benchmarking.traces import record
    return checked(lambda:record(benchmark_trace_folder(run_id),offset))


class AgentBenchmarkRequest(Strict):
    benchmark:Literal['terminal_bench_41','swe_pro_v2','arc_agi_3','tau_bench_20']
    name:str=Field(default='Agent benchmark',min_length=1,max_length=100)
    policy_url:str=Field(default='http://127.0.0.1:11434/v1',max_length=2000)
    policy_model:str=Field(min_length=1,max_length=200)
    user_url:str=Field(default='http://127.0.0.1:11434/v1',max_length=2000)
    user_model:str=Field(default='',max_length=200)
    limit:int|None=Field(default=1,ge=1,le=1000)
    task_ids:list[str]=Field(default_factory=list,max_length=1000)
    game_ids:list[str]=Field(default_factory=lambda:['ls20'],min_length=1,max_length=30)
    max_steps:int=Field(default=100,ge=1,le=1000)
    policy_tokens:int=Field(default=2048,ge=64,le=16384)
    task_timeout_seconds:int=Field(default=3000,ge=60,le=7200)
    timeout_seconds:int=Field(default=14400,ge=120,le=86400)
    max_trace_mb:int=Field(default=128,ge=16,le=512)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    cpus:int=Field(default=2,ge=1,le=32)
    memory_gib:int=Field(default=4,ge=1,le=128)
    swe_subset:Literal['full','hard51']='full'
    tau_domain:Literal['all','airline','retail','telecom']='all'
    language:Literal['all','en','es','pt','hi','zh','ko']='all'
    @model_validator(mode='after')
    def valid(self):
        import re
        from backend.services.environments.research_runtime import policy_url
        policy_url(self.policy_url)
        if not self.policy_model.strip() or self.policy_model.startswith('-'):raise ValueError('Choose a model served by the OpenAI-compatible endpoint')
        if any(not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,240}',v) or '..' in v.split('/') or v.startswith('/') for v in self.task_ids):raise ValueError('Invalid task ID; shell expressions and globs are not accepted')
        if any(not re.fullmatch(r'[a-z][a-z0-9]{3}(?:-[a-f0-9]{8,64})?',v) for v in self.game_ids):raise ValueError('Use a public ARC game ID such as ls20 or ls20-9607627b')
        if self.benchmark=='terminal_bench_41':
            from backend.services.agent_benchmarking.requirements import terminal_ids
            self.task_ids=[v if '/' in v else 'terminal-bench/'+v for v in self.task_ids]
            terminal_ids(self.model_dump())
        if len(set(self.task_ids))!=len(self.task_ids):raise ValueError('Duplicate task IDs')
        if self.benchmark=='tau_bench_20':
            policy_url(self.user_url)
            if not self.user_model.strip():raise ValueError('Select an explicit simulated-user model')
            if self.task_ids and (self.limit is not None or self.tau_domain=='all'):raise ValueError('tau task IDs require one domain and full scope (no simultaneous num-tasks)')
        if self.timeout_seconds<=self.task_timeout_seconds+30:raise ValueError('Job wall-time must exceed the per-task budget by at least 30 seconds')
        return self

class AgentBenchmarkSetup(Strict):
    benchmark:Literal['terminal_bench_41','swe_pro_v2','arc_agi_3','tau_bench_20']

@router.get('/agent-benchmarking/catalog')
def agent_benchmark_catalog():
    from backend.services.agent_benchmarking.runtime import SPECS,status
    return {'benchmarks':[status(PROJECT_ROOT,k) for k in SPECS],'endpoint_note':'Serve your model with vLLM / Ollama or another OpenAI-compatible server. Tool-calling is required for Harbor/tau. Endpoint tokens are read from MAH_AGENT_POLICY_TOKEN / MAH_AGENT_USER_TOKEN, never the run form.'}

@router.post('/agent-benchmarking/install')
def agent_benchmark_install(req:AgentBenchmarkSetup):
    return checked(lambda:launch('agent_benchmark_setup',{'benchmark':req.benchmark,'name':'Install official agent harness','timeout_seconds':3600}))

@router.post('/agent-benchmarking/preflight')
def agent_benchmark_preflight(req:AgentBenchmarkRequest):
    from backend.services.agent_benchmarking.runtime import preflight
    return checked(lambda:preflight(PROJECT_ROOT,req.model_dump()))

@router.post('/agent-benchmarking/start')
def agent_benchmark_start(req:AgentBenchmarkRequest):
    def action():
        from backend.services.agent_benchmarking.runtime import preflight
        check=preflight(PROJECT_ROOT,req.model_dump())
        if not check['ready']:raise ValueError('Agent benchmark preflight failed: '+ '; '.join(row['name']+': '+row['detail'] for row in check['checks'] if not row['ready']))
        return launch('agent_benchmark',req.model_dump())
    return checked(action)


class AgentEndpointRequest(Strict):url:str=Field(min_length=1,max_length=2000)
@router.post('/agent-benchmarking/models')
def agent_benchmark_models(req:AgentEndpointRequest):
    def action():
        from backend.services.environments.research_runtime import policy_url
        from backend.services.environments.transport import NoRedirect
        import urllib.request
        policy_url(req.url)
        headers={'Authorization':'Bearer '+os.environ['MAH_AGENT_POLICY_TOKEN']} if os.environ.get('MAH_AGENT_POLICY_TOKEN') else {}
        request=urllib.request.Request(req.url.rstrip('/')+'/models',headers=headers)
        with urllib.request.build_opener(NoRedirect).open(request,timeout=10) as response:data=response.read(1_000_001)
        if len(data)>1_000_000:raise ValueError('Endpoint model list exceeds 1 MB')
        return {'models':[str(row['id']) for row in json.loads(data).get('data',[]) if isinstance(row,dict) and isinstance(row.get('id'),str)][:500]}
    return checked(action)


class ArchitectureVariant(Strict):
    name: str = Field(min_length=1, max_length=100)
    blueprint: dict


class SeriesRequest(QueueRequest):
    architectures: list[ArchitectureVariant] = Field(default_factory=list, max_length=6)
    compare_vision: bool = False
    kind: Literal['llm', 'vlm', 'vla', 'world']
    algorithms: list[str] = Field(min_length=1, max_length=32)
    learning_rates: list[float] = Field(min_length=1, max_length=32)
    seeds: list[int] = Field(min_length=1, max_length=32)
    sample_size: int | None = Field(default=None, ge=1, le=32)
    search_seed: int = Field(default=42, ge=0, le=2**32-1)
    tasks: list[str] = Field(default_factory=list, max_length=128)
    snapshot: Literal['best', 'final'] = 'final'
    limit: int | None = Field(default=25, ge=1, le=10000)
    context_tokens: int = Field(default=2048, ge=32, le=262144)
    max_new_tokens: int = Field(default=512, ge=16, le=65536)
    preview: bool = True

    @model_validator(mode='after')
    def check_axes(self):
        if any(rate <= 0 for rate in self.learning_rates) or any(not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError('Learning rates must be positive and seeds must be unsigned 32-bit integers')
        return self


@router.post('/series')
def create_series(req: SeriesRequest):
    from backend.services.lab.series import plan
    return checked(lambda: plan(PROJECT_ROOT, req))


@router.get('/series/{identifier}')
def series_report(identifier: str):
    from backend.services.lab.series import report
    return checked(lambda: report(PROJECT_ROOT, identifier))
