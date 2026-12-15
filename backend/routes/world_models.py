"""World model jobs and bounded, non-executing imagined trajectories."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from typing import Literal
import uuid
import threading
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from backend.paths import get_project_root, safe_id, atomic_json
from backend.services import processes
from backend.services.vision_components import VisionComponent, validate_component
from backend.services.vlm_environment import python_command

router = APIRouter()
PROJECT_ROOT = get_project_root(Path(__file__).resolve().parents[2] / 'models-at-home')
RUNS_DIR = PROJECT_ROOT / '.runs'
WORKER = Path(__file__).resolve().parents[1] / 'services' / 'world_worker.py'


class WorldRequest(BaseModel):
    vision_component: VisionComponent | None = None
    model_config = ConfigDict(allow_inf_nan=False)
    stage: Literal['world_model'] = 'world_model'
    architecture: Literal['latent_gru', 'rssm'] = 'latent_gru'
    dataset_path: str = ''
    val_data_path: str = ''
    experiment_name: str = ''
    action_type: Literal['continuous', 'discrete', 'hybrid'] = 'continuous'
    action_dim: int = Field(default=2, ge=1, le=256)
    discrete_classes: list[int] = Field(default_factory=list, max_length=16)
    state_dim: int = Field(default=0, ge=0, le=256)
    image_size: Literal[32, 64, 128] = 32
    sequence_length: int = Field(default=4, ge=1, le=64)
    latent_dim: int = Field(default=32, ge=4, le=256)
    hidden_dim: int = Field(default=128, ge=16, le=512)
    batch_size: int = Field(default=8, ge=1, le=64)
    seed: int = Field(default=42, ge=0, le=2**32-1)
    learning_rate: float = Field(default=.001, gt=0, le=.1)
    max_steps: int = Field(default=500, ge=1, le=10000000)
    save_every: int = Field(default=100, ge=1)
    eval_every: int = Field(default=20, ge=1)
    kl_weight: float = Field(default=.001, ge=0, le=1)
    free_nats: float = Field(default=1., ge=0, le=100)
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    mixed_precision: Literal['no', 'bf16', 'fp16'] = 'no'
    gpu_ids: list[int] = Field(default_factory=list, max_length=1)
    output_dir: str = 'out'
    resume_from_checkpoint: str = ''
    resumed_from_run: str = ''

    @model_validator(mode='after')
    def coherent(self):
        if any(n < 0 for n in self.gpu_ids):
            raise ValueError('GPU id must be nonnegative')
        if self.action_type == 'discrete' and self.action_dim < 2:
            raise ValueError('Discrete actions need at least two classes')
        if self.action_type == 'hybrid' and (not self.discrete_classes or any(not 2 <= n <= 256 for n in self.discrete_classes)):
            raise ValueError('Hybrid actions need discrete_classes in 2..256')
        if self.action_type != 'hybrid' and self.discrete_classes:
            raise ValueError('discrete_classes apply only to hybrid actions')
        if self.batch_size * self.sequence_length * self.image_size ** 2 > 16_777_216:
            raise ValueError('Reduce batch size, sequence length or image size')
        return self


def existing(value, directory=False):
    p = Path(value).expanduser()
    p = (p if p.is_absolute() else PROJECT_ROOT / p).resolve()
    if not value or not (p.is_dir() if directory else p.is_file()):
        raise ValueError(f'Path does not exist: {value}')
    return str(p)


def complete_checkpoint(p):
    try:
        m = json.loads((p / 'complete.json').read_text())
        return m.get('format') == 'mah_world_training_v1' and type(m.get('step')) is int and m['step'] > 0 and all((p / n).stat().st_size > 0 for n in ('training_state.pt', 'model.safetensors', 'world.json'))
    except (OSError, ValueError, AttributeError):
        return False


def normalized(req):
    c = req.model_dump()
    validate_component(c, PROJECT_ROOT)
    c['dataset_path'] = existing(req.dataset_path)
    if req.val_data_path:
        c['val_data_path'] = existing(req.val_data_path)
        if c['val_data_path'] == c['dataset_path']:
            raise ValueError('Holdout must differ from training data')
    if req.resume_from_checkpoint:
        c['resume_from_checkpoint'] = existing(req.resume_from_checkpoint, True)
        if not complete_checkpoint(Path(c['resume_from_checkpoint'])):
            raise ValueError('Incomplete or incompatible world model checkpoint')
    return c


def env(gpus):
    result = os.environ.copy()
    result['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    result['CUDA_VISIBLE_DEVICES'] = str(gpus[0]) if gpus else result.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    return result


def probe(mode, payload, gpus):
    try:
        result = subprocess.run([python_command(), str(WORKER), '--mode', mode], input=json.dumps(payload), text=True,
            capture_output=True, timeout=180, cwd=PROJECT_ROOT, env=env(gpus))
        if result.returncode:
            raise ValueError(result.stderr[-3000:] or f'Worker exited {result.returncode}')
        response = json.loads(result.stdout)
        if not isinstance(response, dict):
            raise ValueError('Invalid world model worker response')
        return response
    except subprocess.TimeoutExpired as exc:
        raise ValueError('World model operation exceeded 180 seconds') from exc


@router.get('/examples')
def examples():
    root = Path(__file__).resolve().parents[2] / 'examples' / 'world-models'
    return {'dataset_path': str(root / 'train.jsonl'), 'val_data_path': str(root / 'validation.jsonl')}


@router.post('/preflight')
def preflight(req: WorldRequest):
    try:
        c=normalized(req)
        report=probe('preflight',c,req.gpu_ids)
        if report.get('ready') and report.get('data_summary'):
            from backend.services.world_resources import remember_data
            remember_data(c,report['data_summary'])
        return report
    except (ValueError, OSError) as exc:
        return {'ready': False, 'checks': [{'name': 'World Models', 'status': 'error', 'detail': str(exc)}]}


@router.post('/start')
def start(req: WorldRequest):
    try:
        c = normalized(req)
        from backend.services.world_resources import enforce
        enforce(req.architecture,'train',c,PROJECT_ROOT)
        python = python_command()
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    run_id = 'world_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    run = safe_id(RUNS_DIR, run_id)
    output = Path(req.output_dir).expanduser()
    output = output if output.is_absolute() else PROJECT_ROOT / output
    c.update(run_id=run_id, model_type='world_model', world_worker_version=1, started_at=datetime.now().isoformat(), output_dir=str((output / run_id).resolve()))
    run.mkdir(parents=True, exist_ok=False)
    Path(c['output_dir']).mkdir(parents=True, exist_ok=False)
    atomic_json(run / 'config.json', c)
    atomic_json(run / 'metrics.json', {'status': 'initializing', 'current_step': 0})
    try:
        processes.launch(run, [python, str(WORKER), '--mode', 'train', '--config', str(run / 'config.json'), '--metrics', str(run / 'metrics.json')], cwd=PROJECT_ROOT, env=env(req.gpu_ids))
    except Exception as exc:
        atomic_json(run / 'metrics.json', {'status': 'error', 'current_step': 0, 'error': str(exc)})
        raise HTTPException(500, f'Could not launch world model worker: {exc}') from exc
    return {'run_id': run_id}


@router.get('/runs')
def runs():
    from backend.routes.training import list_runs
    return {'runs': [r for r in list_runs()['runs'] if r['stage'] == 'world_model']}


@router.post('/stop/{run_id}')
def stop(run_id: str):
    p = safe_id(RUNS_DIR, run_id)
    if not (p / 'config.json').exists():
        raise HTTPException(404, 'Run not found')
    if json.loads((p / 'config.json').read_text()).get('stage') != 'world_model':
        raise HTTPException(400, 'Not a World Model run')
    processes.stop(p)
    return {'success': True}


class PlanningRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    candidates: int = Field(default=128, ge=2, le=1024)
    discount: float = Field(default=.99, ge=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**31-1)


class RolloutRequest(BaseModel):
    planning: PlanningRequest | None = None
    model_config = ConfigDict(allow_inf_nan=False)
    model_path: str
    image_base64: str = Field(max_length=20_000_000)
    actions: list = Field(min_length=1, max_length=64)
    state: list[float] = Field(default_factory=list, max_length=256)
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    gpu_ids: list[int] = Field(default_factory=list, max_length=1)


@router.post('/rollout')
def rollout(req: RolloutRequest):
    try:
        if any(n < 0 for n in req.gpu_ids):
            raise ValueError('GPU id must be nonnegative')
        payload = req.model_dump()
        payload['model_path'] = existing(req.model_path, True)
        return probe('rollout', payload, req.gpu_ids)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc))


# Dataset preparation is separate from model training and requires no GPU runtime.
class PrepareWorldDatasetRequest(BaseModel):
    dataset_id: str
    episodes: int = Field(default=5, ge=2, le=50)
    start_episode: int = Field(default=0, ge=0, le=100000)
    max_frames: int = Field(default=128, ge=5, le=2048)
    image_size: Literal[32,64,128] = 64
    validation_fraction: float = Field(default=.2, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**32-1)


@router.get('/datasets/catalog')
def world_dataset_catalog():
    from backend.services.world_dataset_catalog import CATALOG
    return {'datasets':CATALOG}


def dataset_jobs():
    jobs=[]
    for folder in sorted(RUNS_DIR.glob('worlddata_*'),reverse=True):
        if not folder.is_dir():continue
        try:
            config=json.loads((folder/'config.json').read_text())
            if config.get('stage')!='world_dataset':continue
            status=json.loads((folder/'metrics.json').read_text())
            running=processes.is_running(folder)
            if not running and status.get('status') not in ('completed','error','stopped'):
                status.update(status='error',error='Preparation process interrupted. Retry to reuse downloaded source files.')
            jobs.append(dict(run_id=folder.name,dataset_id=config['dataset_id'],process_running=running,**status))
        except (ValueError,OSError):continue
    return jobs


@router.get('/datasets/jobs')
def list_world_dataset_jobs():
    return {'jobs':dataset_jobs()[:20]}


_dataset_prepare_lock = threading.Lock()


@router.post('/datasets/prepare')
def prepare_world_dataset(req:PrepareWorldDatasetRequest):
    with _dataset_prepare_lock:
        return _prepare_world_dataset(req)


def _prepare_world_dataset(req:PrepareWorldDatasetRequest):
    from backend.services.world_dataset_catalog import dataset_info
    import sys
    try:
        spec=dataset_info(req.dataset_id)
        if req.start_episode+req.episodes>spec['episodes']:raise ValueError('Requested episodes exceed dataset size')
    except ValueError as error:raise HTTPException(400,str(error))
    if any(job['process_running'] for job in dataset_jobs()):raise HTTPException(409,'Another world dataset preparation is running')
    id='worlddata_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    run=safe_id(RUNS_DIR,id);run.mkdir(parents=True)
    output=safe_id(PROJECT_ROOT/'datasets'/'world_models',id)
    config=dict(req.model_dump(),stage='world_dataset',output_dir=str(output))
    atomic_json(run/'config.json',config)
    atomic_json(run/'metrics.json',dict(status='initializing',completed_episodes=0,total_episodes=req.episodes))
    worker=Path(__file__).resolve().parents[1]/'services'/'world_dataset_worker.py'
    try:processes.launch(run,[sys.executable,str(worker),'--config',str(run/'config.json'),'--metrics',str(run/'metrics.json')],cwd=PROJECT_ROOT,env=os.environ.copy())
    except Exception as error:
        atomic_json(run/'metrics.json',dict(status='error',error='Could not start dataset preparation process'))
        raise HTTPException(500,'Could not start dataset preparation process') from error
    return {'run_id':id}


@router.post('/datasets/jobs/{id}/stop')
def stop_world_dataset(id:str):
    run=safe_id(RUNS_DIR,id)
    try:config=json.loads((run/'config.json').read_text())
    except (OSError,ValueError):raise HTTPException(404,'Dataset preparation not found')
    if config.get('stage')!='world_dataset':raise HTTPException(400,'Not a dataset preparation job')
    processes.stop(run)
    import shutil
    output=safe_id(PROJECT_ROOT/'datasets'/'world_models',id)
    shutil.rmtree(output.with_name('.'+id+'.partial'),ignore_errors=True)
    return {'success':True}


def prepared_world_datasets():
    result=[]
    for file in sorted((PROJECT_ROOT/'datasets'/'world_models').glob('worlddata_*/manifest.json')):
        try:
            if file.is_symlink() or file.parent.is_symlink():continue
            value=json.loads(file.read_text())
            if value.get('format')=='mah_world_dataset_v1' and (file.parent/'train.jsonl').is_file() and (file.parent/'validation.jsonl').is_file():
                result.append(value)
        except (ValueError,OSError):continue
    return result


@router.get('/datasets/local')
def list_world_datasets():
    return {'datasets':prepared_world_datasets()}


@router.get('/datasets/{id}/preview')
def preview_world_dataset(id:str):
    import base64
    from io import BytesIO
    from PIL import Image
    root=safe_id(PROJECT_ROOT/'datasets'/'world_models',id)
    if root.is_symlink() or not (root/'manifest.json').is_file():raise HTTPException(404,'Prepared dataset not found')
    try:
        with (root/'train.jsonl').open() as stream:row=json.loads(next(stream))
        images=[]
        for name in row['frames'][:4]:
            file=(root/name).resolve()
            if not file.is_relative_to(root.resolve()):raise ValueError('Frame outside dataset folder')
            with Image.open(file) as frame:
                frame=frame.convert('RGB');frame.thumbnail((192,192));buffer=BytesIO();frame.save(buffer,format='PNG')
                images.append('data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode())
        return dict(episode_id=row['episode_id'],frames=images,actions=row['actions'][:3],states=row.get('states',[])[:4],
            transitions=len(row['actions']),rewards=row.get('rewards',[])[:3],dones=row.get('dones',[])[:3])
    except (ValueError,OSError,KeyError,StopIteration) as error:raise HTTPException(400,str(error))
