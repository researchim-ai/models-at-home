"""Environment connections, isolated probes and owned collection jobs."""
from datetime import datetime
import importlib.util
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Literal
from urllib.parse import urlsplit
import uuid
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field,model_validator
from backend.paths import get_project_root,atomic_json,safe_id,runtime_pythonpath
from backend.services import processes
from backend.services.environments.simulation.fetch import TASKS

router=APIRouter()
PROJECT_ROOT=get_project_root(Path(__file__).resolve().parents[2]/'models-at-home')
WORKER=Path(__file__).resolve().parents[1]/'services/environments/worker.py'
_lock=threading.Lock()

class Connection(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    name:str=Field(default='Grid exploration',min_length=1,max_length=100)
    adapter:Literal['grid','gymnasium','http']='grid'
    env_id:str=Field(default='CartPole-v1',max_length=128,pattern=r'^[A-Za-z0-9_:/.-]+$')
    base_url:str=Field(default='',max_length=2000)
    @model_validator(mode='after')
    def coherent(self):
        if not self.name.strip():raise ValueError('Connection name is required')
        if self.adapter=='http':
            parsed=urlsplit(self.base_url)
            if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Use an http(s) base URL without credentials, query or fragment')
        return self

class Collection(Connection):
    episodes:int=Field(default=10,ge=1,le=1000)
    max_steps:int=Field(default=64,ge=1,le=2000)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    image_size:Literal[32,64,128]=64
    validation_fraction:float=Field(default=.2,ge=0,le=.5)
    policy:Literal['random','expert','ngu']='random'
    ngu_beta:float=Field(default=.3,ge=0,le=1)
    instruction:str=Field(default='Explore the environment',min_length=1,max_length=512)
    @model_validator(mode='after')
    def bounded(self):
        if self.episodes*self.max_steps>10000:raise ValueError('At most 10,000 transitions per collection; reduce episodes or steps')
        if self.validation_fraction and self.episodes<2:raise ValueError('An episode-level validation split requires at least two episodes')
        if self.adapter=='gymnasium' and self.policy=='expert' and self.env_id not in TASKS:raise ValueError('Only registered Fetch tasks support scripted Gymnasium collection; use HTTP expert_action for an external demonstrator')
        if len(self.instruction.encode('utf-8'))>512:raise ValueError('Instruction must fit the VLA 512-byte default limit')
        return self


def environment():
    return dict(os.environ,PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH','')),SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',OMP_NUM_THREADS='2')

@router.get('/catalog')
def catalog():
    return {'adapters':[{'id':'grid','name':'Grid · built in','available':True},{'id':'gymnasium','name':'Gymnasium · installed environments','available':importlib.util.find_spec('gymnasium') is not None},{'id':'http','name':'External HTTP environment','available':True}], 'gym_examples':['CartPole-v1','Pendulum-v1','MountainCar-v0']}

@router.get('/connections')
def connections():
    result=[]
    for path in sorted((PROJECT_ROOT/'environments').glob('*.json')):
        try:result.append({'id':path.stem,**Connection.model_validate_json(path.read_text()).model_dump()})
        except (OSError,ValueError):continue
    return {'connections':result}

@router.post('/connections')
def save_connection(req:Connection):
    identifier=uuid.uuid4().hex
    folder=PROJECT_ROOT/'environments';folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/f'{identifier}.json',req.model_dump())
    return {'id':identifier,**req.model_dump()}

@router.post('/probe')
def probe(req:Collection):
    try:
        with tempfile.TemporaryDirectory(prefix='mah-env-probe-') as folder:
            config=Path(folder)/'config.json';atomic_json(config,req.model_dump())
            result=subprocess.run([sys.executable,str(WORKER),'--config',str(config),'--probe'],env=environment(),capture_output=True,text=True,timeout=25)
        if result.returncode:return {'ready':False,'error':result.stderr[-2000:] or 'Environment probe failed'}
        return json.loads(result.stdout)
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:raise HTTPException(400,str(exc)) from exc


def job(run_id):
    run=safe_id(PROJECT_ROOT/'.runs',run_id)
    if not (run/'config.json').is_file():raise HTTPException(404,'Environment collection not found')
    c=json.loads((run/'config.json').read_text())
    if c.get('stage')!='environments':raise HTTPException(400,'Not an environment collection')
    return run,c

@router.get('/jobs/{run_id}')
def status(run_id:str):
    run,c=job(run_id);output=PROJECT_ROOT/'datasets/environments'/run_id
    return {'run_id':run_id,'config':c,'metrics':json.loads((run/'metrics.json').read_text()) if (run/'metrics.json').exists() else {},'result':json.loads((output/'result.json').read_text()) if (output/'result.json').is_file() else None,'running':processes.is_running(run)}

@router.get('/jobs')
def jobs():
    result=[]
    for path in sorted((PROJECT_ROOT/'.runs').glob('environment_*/config.json'),reverse=True):
        try:result.append(status(path.parent.name))
        except (OSError,ValueError,HTTPException):continue
    return {'runs':result[:100]}

@router.post('/jobs')
def start(req:Collection):
    with _lock:
        if sum(row['running'] for row in jobs()['runs'])>=2:raise HTTPException(409,'At most two active environment collections')
        run_id='environment_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        run=PROJECT_ROOT/'.runs'/run_id;run.mkdir(parents=True)
        output=PROJECT_ROOT/'datasets/environments'/run_id
        c={**req.model_dump(),'stage':'environments','output_dir':str(output),'metrics_path':str(run/'metrics.json')}
        atomic_json(run/'config.json',c);atomic_json(run/'metrics.json',{'status':'initializing','stage':'environments'})
        processes.launch(run,[sys.executable,str(WORKER),'--config',str(run/'config.json')],cwd=PROJECT_ROOT,env=environment())
    return {'run_id':run_id}

@router.post('/jobs/{run_id}/stop')
def stop(run_id:str):
    run,_=job(run_id);processes.stop(run);return {'success':True}

@router.get('/jobs/{run_id}/preview')
def preview(run_id:str):
    job(run_id);output=PROJECT_ROOT/'datasets/environments'/run_id
    frames=output/'frames'
    # Only serve a collector-owned PNG, never a supplied path.
    path=next(iter(sorted(frames.glob('*/*.png'))),None)
    if path is None:raise HTTPException(404,'No frame collected yet')
    if not path.resolve().is_relative_to(output.resolve()):raise HTTPException(400,'Frame escapes collection')
    return FileResponse(path,media_type='image/png')


class DataRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    mode:Literal['hub','generate','import']='hub'
    dataset_id:str='smol-smoltalk'
    generator:Literal['arithmetic','tool-calls','reasoning-gym','reasoning-core','textarena','openenv','external','research','rl-tasks']='arithmetic'
    rl_candidates_per_task:int=Field(default=4,ge=1,le=8)
    rl_generation_mode:Literal['verified','candidates']='verified'
    rl_temperature:float=Field(default=.7,ge=0,le=2)
    research_options:str=Field(default='{}',max_length=10000)
    research_python:str=Field(default='',max_length=2000)
    reasoning_task:str=Field(default='leg_counting',max_length=80)
    core_task:str=Field(default='graph_pathfinding',max_length=80)
    difficulty:int=Field(default=0,ge=0,le=2)
    textarena_game:str=Field(default='TicTacToe-v0',max_length=80)
    policy_mode:Literal['baseline','model']='baseline'
    policy_url:str=Field(default='http://127.0.0.1:8080/v1',max_length=2000)
    policy_model:str=Field(default='',max_length=200)
    policy_tokens:int=Field(default=256,ge=16,le=4096)
    rollout_steps:int=Field(default=16,ge=1,le=64)
    task_source_run:str=Field(default='',max_length=128,pattern=r'^[A-Za-z0-9_-]*$')
    collector_argv:str=Field(default='[]',max_length=16000)
    collector_cwd:str=Field(default='',max_length=2000)
    collector_export:str=Field(default='traces.jsonl',max_length=500)
    collector_timeout:int=Field(default=900,ge=5,le=7200)
    openenv_demo:bool=True
    openenv_docker:bool=False
    environment_memory_gb:int=Field(default=4,ge=1,le=32)
    environment_cpus:int=Field(default=2,ge=1,le=16)
    environment_repo:Literal['openenv/echo_env','openenv/coding_env','openenv/browsergym_env','openenv/terminus_env','openenv/grid_world_env','openenv/chess_env']='openenv/echo_env'
    environment_url:str=Field(default='http://127.0.0.1:8001',max_length=2000)
    environment_profile:str=Field(default='custom',max_length=80)
    environment_instruction:str=Field(default='Complete the task using the available actions.',max_length=2000)
    environment_reset:str=Field(default='{}',max_length=10000)
    min_episode_reward:float=Field(default=1,ge=-1000000,le=1000000)
    keep_winners_only:bool=True
    import_format:Literal['auto','jsonl','messages','adp','harbor','tau2','verifiers','research']='auto'
    local_path:str=Field(default='',max_length=2000)
    target:Literal['llm','vlm']='llm'
    limit:int=Field(default=100,ge=1,le=50000)
    trace_mode:Literal['preserve','answer_only']='preserve'
    successful_only:bool=True
    min_average_reward:float=Field(default=0,ge=0,le=1)
    source_offset:int=Field(default=0,ge=0,le=10000000)
    source_revision:str=Field(default='',max_length=40,pattern=r'^$|^[0-9a-f]{40}$')
    max_export_mb:int=Field(default=512,ge=16,le=2048)
    validation_fraction:float=Field(default=.1,ge=0,le=.5)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    messages_field:str=Field(default='messages',min_length=1,max_length=100)
    prompt_field:str=Field(default='prompt',min_length=1,max_length=100)
    response_field:str=Field(default='response',min_length=1,max_length=100)
    image_field:str=Field(default='image',min_length=1,max_length=100)
    @model_validator(mode='after')
    def valid_source(self):
        if self.mode=='generate':
            from backend.services.environments.providers import REASONING_TASKS,CORE_TASKS,TEXTARENA_GAMES
            if self.reasoning_task not in REASONING_TASKS:raise ValueError('Unknown approved Reasoning Gym task')
            if self.core_task not in CORE_TASKS:raise ValueError('Unknown approved Reasoning Core task')
            if self.textarena_game not in TEXTARENA_GAMES:raise ValueError('Unknown approved TextArena game')
            if self.generator=='rl-tasks':
                from backend.services.environments.research_runtime import policy_url
                policy_url(self.policy_url)
                if not self.task_source_run:raise ValueError('Choose a completed RL task pool')
                if not self.policy_model.strip():raise ValueError('Policy model name is required')
                if self.limit*self.rl_candidates_per_task>1000:raise ValueError('At most 1,000 RL candidate requests per job')
            if self.generator=='research':
                from backend.services.environments.research_profiles import profile
                from backend.services.environments.research_runtime import options,policy_url
                spec=profile(self.environment_profile)
                research_opts=options(self.environment_profile,self.research_options)
                if self.task_source_run:raise ValueError('Research SDKs use their own task selection; use the external collector for RL task pools')
                if spec['id']=='envscaler' and not all(research_opts.get(key) for key in ('env_items_path','task_items_path')):raise ValueError('Select EnvScaler environment and task JSON assets')
                if self.limit*self.rollout_steps>1000:raise ValueError('At most 1,000 research steps per job')
                if self.target!=spec['target']:raise ValueError('This profile exports '+spec['target']+' data')
                if spec['runner'] in ('sdk','synthesis'):
                    policy_url(self.policy_url)
                    if not self.policy_model.strip():raise ValueError('Policy model name is required')
                if spec['id']=='agent-world' and self.rollout_steps<2:raise ValueError('Agent-World chains need at least two steps')
                if spec['markers'] and not self.collector_cwd.strip():raise ValueError('Select the prepared upstream repository')
                if spec['runner']=='collector':
                    from backend.services.environments.external_collector import argv_config
                    argv_config(self.collector_argv)
                    path=Path(self.collector_export)
                    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in self.collector_export:raise ValueError('Collector export must be relative to {output_dir}')
            if self.generator=='external':
                from backend.services.environments.external_collector import argv_config
                argv=argv_config(self.collector_argv)
                if self.task_source_run and not any('{task_file}' in argument for argument in argv):raise ValueError('Include {task_file} to pass the selected RL task pool to the collector')
                path=Path(self.collector_export)
                if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in self.collector_export:raise ValueError('Collector export must be relative to {output_dir}')
            if self.generator=='openenv':
                if self.openenv_docker and self.environment_repo=='openenv/terminus_env':raise ValueError('Current Terminus needs E2B_API_KEY and a separately configured compatible OpenEnv server; choose an external URL')
                if self.limit*self.rollout_steps>1000:raise ValueError('At most 1,000 environment steps per job')
                try:reset=json.loads(self.environment_reset)
                except ValueError as error:raise ValueError('Reset options must be a JSON object') from error
                if not isinstance(reset,dict) or 'seed' in reset:raise ValueError('Reset options must be an object; use the Seed field for seed')
                if self.policy_mode=='baseline' and not self.openenv_demo:raise ValueError('Real external environments require a model policy')
                if self.openenv_demo and self.openenv_docker:raise ValueError('Choose either local demo or Docker source')
                if not self.openenv_demo and not self.openenv_docker:
                    parsed=urlsplit(self.environment_url)
                    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Use an http(s) OpenEnv URL without credentials/query/fragment')
            if self.generator in ('textarena','openenv'):
                if self.policy_mode=='model':
                    parsed=urlsplit(self.policy_url)
                    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Invalid policy URL')
                    if not self.policy_model.strip():raise ValueError('Policy model name is required')
            if self.generator=='textarena':
                if self.limit*self.rollout_steps>1000:raise ValueError('At most 1,000 agent turns per job; reduce episodes or rollout steps')
                if self.policy_mode=='baseline' and self.textarena_game!='TicTacToe-v0':raise ValueError('The visible-move baseline supports only TicTacToe; choose a model policy for other games')
                if self.policy_mode=='model':
                    parsed=urlsplit(self.policy_url)
                    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Use an http(s) policy base URL without embedded credentials/query/fragment')
                    if not self.policy_model.strip():raise ValueError('Policy model name is required')
        if self.mode=='hub':
            from backend.services.environments.data_catalog import dataset
            dataset(self.dataset_id)
        if self.mode=='import' and not self.local_path.strip():raise ValueError('Local JSONL path is required')
        return self

def research_python(value='',profile=''):
    if not value:return provider_python()
    path=Path(value).expanduser().resolve()
    if not path.is_file() or not os.access(path,os.X_OK):raise ValueError('Select an executable isolated Python')
    return str(path)


class ResearchProbeRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    environment_profile:str=Field(max_length=80)
    collector_cwd:str=Field(default='',max_length=2000)
    research_python:str=Field(default='',max_length=2000)
    rl_candidates_per_task:int=Field(default=4,ge=1,le=8)
    rl_generation_mode:Literal['verified','candidates']='verified'
    rl_temperature:float=Field(default=.7,ge=0,le=2)
    research_options:str=Field(default='{}',max_length=10000)
    collector_argv:str=Field(default='[]',max_length=16000)


@router.post('/data/research/probe')
def research_probe(req:ResearchProbeRequest):
    from backend.services.environments.research_runtime import options
    try:
        options(req.environment_profile,req.research_options)
        python=research_python(req.research_python,req.environment_profile)
        result=subprocess.run([python,str(WORKER.parent/'research_probe.py')],input=req.model_dump_json(),env={**environment(),'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=25)
        if result.returncode:raise ValueError('Research runtime probe failed: '+result.stdout[-1500:]+result.stderr[-1000:])
        return json.loads(result.stdout)
    except (ValueError,OSError,subprocess.TimeoutExpired) as error:raise HTTPException(400,str(error)) from error


def provider_python():
    from backend.services.runtime_environment import python_command as runtime_python
    return runtime_python('MAH_ENVIRONMENTS_PYTHON')


@lru_cache(maxsize=4)
def provider_status(python):
    result=subprocess.run([python,str(WORKER.parent/'provider_probe.py')],env={**environment(),'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=25)
    if result.returncode:raise ValueError('Environment runtime probe failed: '+result.stderr[-1200:])
    return json.loads(result.stdout)


@router.get('/data/catalog')
def data_catalog(refresh:bool=False):
    from backend.services.environments.data_catalog import DATASETS,GENERATORS,FRAMEWORKS
    from backend.services.environments.providers import REASONING_TASKS,CORE_TASKS,TEXTARENA_GAMES
    if refresh:provider_status.cache_clear()
    try:status=provider_status(provider_python())
    except (ValueError,OSError,subprocess.TimeoutExpired) as error:
        status={'providers':[{'id':name,'available':False,'version':None,'error':str(error)} for name in ('reasoning-gym','reasoning-core','textarena')],'python':os.environ.get('MAH_ENVIRONMENTS_PYTHON',sys.executable),'reasoning_tasks':REASONING_TASKS,'core_tasks':CORE_TASKS,'textarena_games':TEXTARENA_GAMES}
    return {'datasets':DATASETS,'generators':GENERATORS,'frameworks':FRAMEWORKS,**status,'reasoning_gym_available':next(row['available'] for row in status['providers'] if row['id']=='reasoning-gym')}


def data_job(run_id):
    run=safe_id(PROJECT_ROOT/'.runs',run_id)
    if not (run/'config.json').is_file():raise HTTPException(404,'Data preparation job not found')
    c=json.loads((run/'config.json').read_text())
    if c.get('stage')!='environment_data':raise HTTPException(400,'Not an environment data job')
    output=PROJECT_ROOT/'datasets/agent-data'/run_id
    return run,{'run_id':run_id,'config':c,'running':processes.is_running(run),'metrics':json.loads((run/'metrics.json').read_text()) if (run/'metrics.json').is_file() else {},'result':json.loads((output/'result.json').read_text()) if (output/'result.json').is_file() else None}

@router.get('/data/jobs')
def data_jobs():
    result=[]
    for path in sorted((PROJECT_ROOT/'.runs').glob('agentdata_*/config.json'),reverse=True):
        try:result.append(data_job(path.parent.name)[1])
        except (OSError,ValueError,HTTPException):continue
    return {'runs':result[:100]}

@router.get('/data/jobs/{run_id}')
def data_status(run_id:str):return data_job(run_id)[1]

@router.post('/data/jobs')
def prepare_data(req:DataRequest):
    try:python=research_python(req.research_python,req.environment_profile) if req.mode=='generate' and req.generator=='research' else openenv_python() if req.mode=='generate' and req.generator=='openenv' else provider_python() if req.mode=='generate' else sys.executable
    except ValueError as error:raise HTTPException(400,str(error)) from error
    if req.mode=='generate' and req.generator=='research':
        check=research_probe(ResearchProbeRequest(**{key:getattr(req,key) for key in ResearchProbeRequest.model_fields}))
        if not check['dependencies_ready']:raise HTTPException(400,{'message':'Research environment dependencies are not ready','checks':check['checks']})
    task_source=None
    if req.mode=='generate' and req.generator in ('external','rl-tasks') and req.task_source_run:
        from backend.services.environments.library import owned_dataset,split_file
        try:
            folder,task_source=owned_dataset(PROJECT_ROOT,req.task_source_run)
            if task_source['target']!='tasks':raise ValueError('Select an RL task pool as collector input')
            if req.generator=='rl-tasks':
                caps=task_source.get('task_capabilities',{'native_candidates':True,'native_verified':False,'modalities':['llm']})
                if not caps['native_candidates']:raise ValueError('Task IDs need an environment collector; there is no initial observation for native candidate generation')
                if req.rl_generation_mode=='verified' and not caps['native_verified']:raise ValueError('This pool requires an external verifier; choose unscored candidates or an installed collector')
                if caps['modalities']!=[req.target]:raise ValueError('Choose a separate text or visual pool and its matching output modality')
            task_source={**task_source,'train_path':str(split_file(folder,task_source,'train'))}
            if not Path(task_source['train_path']).is_file():raise ValueError('RL task file is missing')
        except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error
    with _lock:
        if sum(row['running'] for row in data_jobs()['runs'])>=2:raise HTTPException(409,'At most two active data preparation jobs')
        run_id='agentdata_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        run=PROJECT_ROOT/'.runs'/run_id;run.mkdir(parents=True)
        c=req.model_dump()
        if task_source:
            c['task_source_file']=task_source['train_path']
            c['task_source_provenance']={'run_id':req.task_source_run,'revision':task_source.get('revision'),'source':task_source.get('source')}
        if c['local_path']:
            path=Path(c['local_path']).expanduser();c['local_path']=str((path if path.is_absolute() else PROJECT_ROOT/path).resolve())
        c.update(stage='environment_data',output_dir=str(PROJECT_ROOT/'datasets/agent-data'/run_id),metrics_path=str(run/'metrics.json'))
        atomic_json(run/'config.json',c);atomic_json(run/'metrics.json',{'status':'initializing','stage':'environment_data'})
        processes.launch(run,[python,str(WORKER.parent/'data_worker.py'),'--config',str(run/'config.json')],cwd=PROJECT_ROOT,env={**environment(),'PYTHONHASHSEED':str(req.seed),'CUDA_VISIBLE_DEVICES':''})
    return {'run_id':run_id}

@router.post('/data/jobs/{run_id}/stop')
def stop_data(run_id:str):
    run,_=data_job(run_id);processes.stop(run);return {'success':True}


class MergeRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    name:str=Field(default='Combined agent dataset',min_length=1,max_length=100)
    source_runs:list[str]=Field(min_length=2,max_length=50)
    split_policy:Literal['preserve','resplit']='preserve'
    validation_fraction:float=Field(default=.1,ge=0,le=.5)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    max_export_mb:int=Field(default=512,ge=16,le=2048)
    @model_validator(mode='after')
    def unique_sources(self):
        if len(set(self.source_runs))!=len(self.source_runs):raise ValueError('Choose each source dataset once')
        if not self.name.strip():raise ValueError('Dataset name is required')
        return self

@router.post('/data/merge')
def merge_data(req:MergeRequest):
    from backend.services.environments.library import owned_dataset
    try:
        targets={owned_dataset(PROJECT_ROOT,identifier)[1]['target'] for identifier in req.source_runs}
        if len(targets)!=1:raise ValueError('Choose sources with the same LLM, VLM, preference or RL-task format')
    except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error
    with _lock:
        if sum(row['running'] for row in data_jobs()['runs'])>=2:raise HTTPException(409,'At most two active data preparation jobs')
        run_id='agentdata_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        run=PROJECT_ROOT/'.runs'/run_id;run.mkdir(parents=True)
        c={**req.model_dump(),'mode':'merge','stage':'environment_data','workspace_root':str(PROJECT_ROOT),'output_dir':str(PROJECT_ROOT/'datasets/agent-data'/run_id),'metrics_path':str(run/'metrics.json')}
        atomic_json(run/'config.json',c);atomic_json(run/'metrics.json',{'status':'initializing','stage':'environment_data'})
        processes.launch(run,[sys.executable,str(WORKER.parent/'data_worker.py'),'--config',str(run/'config.json')],cwd=PROJECT_ROOT,env={**environment(),'CUDA_VISIBLE_DEVICES':''})
    return {'run_id':run_id}

@router.get('/data/jobs/{run_id}/records')
def dataset_records(run_id:str,split:Literal['train','validation']='train',offset:int=0,limit:int=10,search:str=''):
    from backend.services.environments.library import owned_dataset,browse
    if not 0<=offset<=200000 or not 1<=limit<=50 or len(search)>200:raise HTTPException(400,'Invalid page or search')
    try:
        folder,result=owned_dataset(PROJECT_ROOT,run_id)
        return browse(folder,result,split,offset,limit,search)
    except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error

@router.get('/data/jobs/{run_id}/records/{index}')
def dataset_record(run_id:str,index:int,split:Literal['train','validation']='train'):
    from backend.services.environments.library import owned_dataset,split_file,records
    if not 0<=index<=200000:raise HTTPException(400,'Invalid record index')
    try:
        folder,result=owned_dataset(PROJECT_ROOT,run_id)
        for number,row in records(split_file(folder,result,split)):
            if number==index:return {'index':index,'record':row}
    except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error
    raise HTTPException(404,'Record not found')

@router.get('/data/jobs/{run_id}/download')
def download_dataset(run_id:str,split:Literal['train','validation','manifest']='train'):
    from backend.services.environments.library import owned_dataset,split_file
    try:
        folder,result=owned_dataset(PROJECT_ROOT,run_id)
        path=folder/'manifest.json' if split=='manifest' else split_file(folder,result,split)
        if not path.is_file():raise ValueError('No file for this split')
        return FileResponse(path,filename=run_id+'-'+path.name,media_type='application/json' if split=='manifest' else 'application/x-ndjson')
    except (ValueError,OSError,KeyError) as error:raise HTTPException(400,str(error)) from error


def openenv_python():
    return provider_python()

@router.get('/data/openenv/runtime')
def openenv_status():
    folder=PROJECT_ROOT/'environment-runtimes/openenv'
    run=PROJECT_ROOT/'.runs/openenv_setup'
    state=json.loads((run/'metrics.json').read_text()) if (run/'metrics.json').is_file() else {'status':'not_installed'}
    ready=openenv_installed(openenv_python())
    if ready and state.get('status')=='not_installed':state['status']='ready_external'
    return {**state,'ready':ready,'running':processes.is_running(run),'python':openenv_python()}

@router.post('/data/openenv/install')
def install_openenv():
    with _lock:
        run=PROJECT_ROOT/'.runs/openenv_setup'
        if processes.is_running(run):raise HTTPException(409,'Runtime installation is already running')
        run.mkdir(parents=True,exist_ok=True)
        atomic_json(run/'metrics.json',{'status':'installing','stage':'openenv_setup'})
        processes.launch(run,[sys.executable,str(WORKER.parent/'runtime_worker.py'),'--root',str(PROJECT_ROOT/'environment-runtimes/openenv'),'--metrics',str(run/'metrics.json')],cwd=PROJECT_ROOT,env=environment())
    return {'success':True}


class OpenEnvConnection(BaseModel):
    url:str=Field(max_length=2000)
    @model_validator(mode='after')
    def valid_url(self):
        parsed=urlsplit(self.url)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Use an http(s) URL without credentials/query/fragment')
        return self

@router.post('/data/openenv/probe')
def probe_openenv(req:OpenEnvConnection):
    from backend.services.environments.openenv_runtime import action_schema
    try:return {'action':action_schema(req.url),'protocol':'OpenEnv simulation / WebSocket; schema endpoint checked'}
    except (ValueError,OSError) as error:raise HTTPException(400,str(error)) from error


@router.get('/data/jobs/{run_id}/records/{index}/image')
def dataset_record_image(run_id:str,index:int,split:Literal['train','validation']='train'):
    from PIL import Image
    record=dataset_record(run_id,index,split)['record']
    path=Path(record.get('image','')).resolve()
    if not path.is_file() or not path.is_relative_to((PROJECT_ROOT/'datasets').resolve()):raise HTTPException(404,'No owned dataset image')
    try:
        with Image.open(path) as image:
            if image.width*image.height>16000000:raise ValueError('Image exceeds 16 megapixels')
            image.verify()
    except (ValueError,OSError) as error:raise HTTPException(400,'Invalid dataset image') from error
    return FileResponse(path,media_type='image/png')


class GenerationPreset(BaseModel):
    name:str=Field(min_length=1,max_length=100)
    config:DataRequest

@router.get('/data/connections')
def generation_connections():
    result=[]
    for path in sorted((PROJECT_ROOT/'environments/agent').glob('*.json')):
        try:result.append({'id':path.stem,**GenerationPreset.model_validate_json(path.read_text()).model_dump()})
        except (ValueError,OSError):continue
    return {'connections':result}

@router.post('/data/connections')
def save_generation_connection(req:GenerationPreset):
    if req.config.mode!='generate':raise HTTPException(400,'Only generation presets can be saved')
    identifier=uuid.uuid4().hex
    atomic_json(PROJECT_ROOT/'environments/agent'/(identifier+'.json'),req.model_dump())
    return {'id':identifier}

@router.get('/data/jobs/{run_id}/logs')
def data_logs(run_id:str):
    run,_=data_job(run_id)
    def tail(path):
        if not path.is_file():return ''
        with path.open('rb') as handle:
            handle.seek(max(0,path.stat().st_size-12000));return handle.read().decode('utf-8',errors='replace')
    return {'stdout':tail(run/'stdout.log'),'stderr':tail(run/'stderr.log')}


@lru_cache(maxsize=4)
def openenv_installed(python):
    try:
        result=subprocess.run([python,'-c',"from importlib.metadata import version; print(version('openenv'))"],capture_output=True,text=True,timeout=10)
        return result.returncode==0 and result.stdout.strip()=='0.15.0'
    except (OSError,subprocess.TimeoutExpired):return False

@router.post('/data/openenv/install/stop')
def stop_openenv_install():
    processes.stop(PROJECT_ROOT/'.runs/openenv_setup')
    return {'success':True}


@router.get('/data/jobs/{run_id}/rollouts')
def raw_candidate_records(run_id:str,offset:int=0,limit:int=5):
    from backend.services.environments.library import records
    _,data=data_job(run_id)
    if data['config'].get('generator') not in ('rl-tasks','research'):raise HTTPException(400,'Raw rollout preview is available for model candidate and SDK collection')
    if not 0<=offset<=1000 or not 1<=limit<=5:raise HTTPException(400,'Invalid candidate page')
    path=PROJECT_ROOT/'datasets/agent-data'/run_id/'rollouts.jsonl'
    result=[];more=False
    try:
        for index,row in records(path):
            if index<offset:continue
            if len(result)>=limit:more=True;break
            result.append({'index':index,'record':row})
    except (OSError,ValueError) as error:raise HTTPException(400,str(error)) from error
    return {'rows':result,'has_more':more,'next_offset':offset+len(result)}


@router.get('/data/training/runtime/{kind}')
def training_runtime_status(kind:Literal['gem','harbor']):
    folder=PROJECT_ROOT/'environment-runtimes'/kind
    run=PROJECT_ROOT/'.runs'/('training_setup_'+kind)
    path=Path(provider_python())
    state=json.loads((run/'metrics.json').read_text()) if (run/'metrics.json').is_file() else {'status':'not_installed'}
    return {**state,'ready':path.is_file() and (folder/'ready.json').is_file() and importlib.util.find_spec('gem' if kind=='gem' else 'harbor') is not None,'python':str(path),'running':processes.is_running(run)}


@router.post('/data/training/runtime/{kind}/install')
def install_training_runtime(kind:Literal['gem','harbor']):
    with _lock:
        run=PROJECT_ROOT/'.runs'/('training_setup_'+kind)
        if processes.is_running(run):raise HTTPException(409,'Runtime installation is already running')
        run.mkdir(parents=True,exist_ok=True)
        atomic_json(run/'metrics.json',{'status':'installing'})
        processes.launch(run,[sys.executable,str(WORKER.parent/'training_setup_worker.py'),'--kind',kind,
                         '--root',str(PROJECT_ROOT/'environment-runtimes'/kind),'--metrics',str(run/'metrics.json')],
                         cwd=PROJECT_ROOT,env=environment())
    return {'success':True}


@router.post('/ngu/notebook')
def ngu_notebook(req: Collection, language: Literal['ru', 'en'] = 'en'):
    from backend.services.environments.ngu_notebook import build
    if req.policy != 'ngu':
        raise HTTPException(422, 'Select Never Give Up to export this notebook')
    return build(req, language == 'ru')
