"""Separate VLA experiments: demonstrations -> action policy -> prediction."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from backend.services.pipelines.stages import stage_for
from backend.paths import get_project_root, safe_id, atomic_json
from backend.services import processes
from backend.services.vision_components import VisionComponent, validate_component
from backend.services.vlm_environment import python_command

router = APIRouter()
PROJECT_ROOT = get_project_root(Path(__file__).resolve().parents[2] / 'models-at-home')
RUNS_DIR = PROJECT_ROOT / '.runs'
WORKER = stage_for('vla', 'vla_sft').path


class VLATrainingRequest(BaseModel):
    vision_component: VisionComponent | None = None
    model_config = ConfigDict(allow_inf_nan=False)
    research_diagnostics: bool = False
    online_env: Literal['','grid','FetchReach-v4','FetchPush-v4','FetchPickAndPlace-v4','FetchSlide-v4'] = ''
    compare_initial: bool = False
    online_learning_rate: float | None = Field(default=None, gt=0, le=.01)
    online_after: int = Field(default=10,ge=0)
    online_horizon: int = Field(default=16,ge=1,le=64)
    online_group: int = Field(default=4,ge=2,le=16)
    online_eval: int = Field(default=4,ge=1,le=16)
    online_sigma: float = Field(default=.2,ge=.01,le=1)
    offline_method: Literal['bc', 'iql', 'awac', 'cql'] = 'bc'
    discount: float = Field(default=.99, ge=0, le=1)
    target_tau: float = Field(default=.005, gt=0, le=1)
    adv_temperature: float = Field(default=1., ge=.001, le=100)
    iql_expectile: float = Field(default=.7, gt=0, lt=1)
    cql_alpha: float = Field(default=1., gt=0, le=100)
    stage: Literal['vla_sft'] = 'vla_sft'
    architecture: Literal['native_vla', 'vlm_action', 'blueprint_vla', 'openvla', 'smolvla', 'act', 'pi0'] = 'native_vla'
    training_backend: Literal['transformers', 'unsloth'] = 'transformers'
    domain: Literal['robotics', 'simulation', 'desktop'] = 'robotics'
    action_type: Literal['continuous', 'discrete', 'hybrid'] = 'continuous'
    action_names: list[str] = []
    discrete_classes: list[int] = []
    discrete_names: list[str] = []
    discrete_labels: list[list[str]] = []
    model_blueprint: str = ''
    model_blueprint_spec: dict | None = None
    source_blueprint_spec: dict | None = None
    vision_patch_size: int = Field(default=8, ge=2, le=32)
    vision_image_size: int = Field(default=32, ge=16, le=256)
    policy_camera_key: str = ''
    policy_revision: str = ''
    policy_train_expert_only: bool = True
    act_pretrained_backbone: bool = False
    act_dim_model: int = Field(default=256, ge=32, le=1024, multiple_of=8)
    act_encoder_layers: int = Field(default=4, ge=1, le=12)
    model_path: str = ''
    dataset_path: str = ''
    val_data_path: str = ''
    experiment_name: str = ''
    action_dim: int = Field(default=7, ge=1, le=4096)
    action_horizon: int = Field(default=8, ge=1, le=256)
    state_dim: int = Field(default=7, ge=0, le=1024)
    hidden_dim: int = Field(default=128, ge=16, le=4096)
    image_size: int = Field(default=64, ge=16, le=512)
    vision_grid: int = Field(default=4, ge=1, le=8)
    max_instruction_bytes: int = Field(default=512, ge=1, le=8192)
    batch_size: int = Field(default=8, ge=1, le=128)
    gradient_accumulation: int = Field(default=1, ge=1, le=128)
    seed: int = Field(default=42, ge=0, le=2**32-1)
    learning_rate: float = Field(default=0.0003, gt=0, le=1)
    max_steps: int = Field(default=500, ge=1)
    warmup_steps: int = Field(default=0, ge=0)
    save_every: int = Field(default=100, ge=1)
    eval_every: int = Field(default=20, ge=1)
    mixed_precision: Literal['no', 'bf16', 'fp16'] = 'bf16'
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    gpu_ids: list[int] = []
    output_dir: str = 'out'
    tuning_method: Literal['full', 'lora', 'qlora'] = 'full'
    lora_r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0, lt=1)
    lora_target_modules: list[str] = []
    lora_modules_to_save: list[str] = []
    freeze_vision_tower: bool = True
    gradient_checkpointing: bool = True
    seq_len: int = Field(default=2048, ge=1)
    min_pixels: int | None = Field(default=None, ge=1)
    max_pixels: int | None = Field(default=None, ge=1)
    resume_from_checkpoint: str = ''
    resumed_from_run: str = ''

    @model_validator(mode='after')
    def coherent(self):
        from backend.services.vla_policies import validate_contract
        validate_contract(self.model_dump())
        if self.online_env:
            grid = self.online_env=='grid'
            if (self.architecture!='native_vla' or self.offline_method!='bc' or self.action_horizon!=1
                    or self.action_type!=('discrete' if grid else 'continuous') or self.action_dim!=4
                    or self.state_dim!=(4 if grid else 13 if self.online_env=='FetchReach-v4' else 28)):
                raise ValueError('Choose a matching native simulation dataset with a single-step action')
            if self.online_after>=self.max_steps or self.warmup_steps>self.online_after:
                raise ValueError('Online GRPO needs at least one step after warmup and demonstrations')
            if self.mixed_precision!='no' or self.gradient_accumulation!=1 or self.image_size>128:
                raise ValueError('Online VLA requires FP32, accumulation 1 and images up to 128px')
        if self.offline_method != 'bc':
            if self.architecture != 'native_vla' or self.action_horizon != 1:
                raise ValueError('Offline RL requires Native VLA and one action per transition')
            if self.action_type != 'discrete' and not (self.offline_method == 'iql' and self.action_type == 'continuous'):
                raise ValueError('Select discrete actions for AWAC/CQL or continuous/discrete actions for IQL')
        if len(self.gpu_ids) > 1 or any(value < 0 for value in self.gpu_ids):
            raise ValueError('VLA supports one selected GPU')
        if self.architecture == 'native_vla' and self.vision_grid > self.image_size // 4:
            raise ValueError('vision_grid exceeds encoded image resolution')
        if self.architecture in ('native_vla', 'blueprint_vla') and self.training_backend != 'transformers':
            raise ValueError('Unsloth accelerates VLM backbones; native VLA uses our PyTorch model')
        if self.architecture in ('native_vla', 'blueprint_vla') and self.tuning_method != 'full':
            raise ValueError('Native VLA uses full tuning. LoRA/QLoRA require VLM action architecture')
        if self.architecture == 'vlm_action' and not self.model_path.strip():
            raise ValueError('Choose a VLM backbone model_path')
        if self.action_type == 'discrete' and self.action_dim < 2:
            raise ValueError('Discrete actions require at least two classes')
        if self.action_type == 'hybrid' and (not self.discrete_classes or len(self.discrete_classes) > 32 or any(not 2 <= n <= 4096 for n in self.discrete_classes)):
            raise ValueError('Hybrid policy needs 1..32 discrete_classes, each in 2..4096')
        if self.discrete_labels and (self.action_type != 'hybrid' or len(self.discrete_labels) != len(self.discrete_classes) or any(len(row) != size for row, size in zip(self.discrete_labels, self.discrete_classes))):
            raise ValueError('discrete_labels must match every hybrid category class count')
        for names in [self.action_names, self.discrete_names, *self.discrete_labels]:
            if any(not name.strip() for name in names) or len(names) != len(set(names)):
                raise ValueError('Action/control labels must be nonempty and unique')
        if self.hidden_dim * self.action_horizon * (self.action_dim + sum(self.discrete_classes)) > 100_000_000:
            raise ValueError('Action head exceeds 100M parameters; reduce dimensions, horizon or hidden_dim')
        if self.action_names and len(self.action_names) != self.action_dim:
            raise ValueError('action_names must match action_dim')
        if self.discrete_names and len(self.discrete_names) != len(self.discrete_classes):
            raise ValueError('discrete_names must match discrete_classes')
        if self.action_type != 'discrete' and self.action_dim > 256:
            raise ValueError('Continuous action vectors are limited to 256 coordinates')
        if self.max_pixels and self.min_pixels and self.min_pixels > self.max_pixels:
            raise ValueError('min_pixels exceeds max_pixels')
        return self


def existing(value, label, *, file=True):
    if not value:
        raise ValueError(f'{label} is required')
    path = Path(value).expanduser()
    path = path if path.is_absolute() else PROJECT_ROOT / path
    path = path.resolve()
    if not (path.is_file() if file else path.is_dir()):
        raise ValueError(f'{label} does not exist: {path}')
    return str(path)


def complete_checkpoint(directory):
    try:
        marker = json.loads((directory / 'complete.json').read_text())
        return (isinstance(marker, dict) and marker.get('format') == 'mah_vla_training_v1'
                and isinstance(marker.get('step'), int) and marker['step'] > 0
                and (directory / 'training_state.pt').stat().st_size > 0)
    except (OSError, ValueError):
        return False


def normalized(req):
    config = req.model_dump()
    validate_component(config, PROJECT_ROOT)
    if req.architecture == 'blueprint_vla':
        from backend.services.blueprint_multimodal import normalize
        normalize(config, PROJECT_ROOT, task='vla')
    config['data_path'] = config['dataset_path'] = existing(req.dataset_path, 'dataset_path')
    if req.val_data_path:
        config['val_data_path'] = existing(req.val_data_path, 'val_data_path')
        if config['val_data_path'] == config['data_path']:
            raise ValueError('Holdout must differ from training dataset')
    if req.model_path and req.architecture in ('vlm_action','openvla','smolvla','act','pi0'):
        local = Path(req.model_path).expanduser()
        if not local.is_absolute() and (PROJECT_ROOT / local).exists():
            local = PROJECT_ROOT / local
        if local.exists():
            config['model_path'] = str(local.resolve())
        config['base_model_path'] = config['model_path']
    if req.resume_from_checkpoint:
        directory = Path(existing(req.resume_from_checkpoint, 'checkpoint', file=False))
        if not complete_checkpoint(directory):
            raise ValueError('Resume needs a complete VLA optimizer checkpoint')
        config['resume_from_checkpoint'] = str(directory)
    config['use_flash_attention'] = False
    config['freeze_projector'] = False
    config['freeze_language_model'] = False
    return config


def probe(mode, payload, gpu_ids):
    try:
        from backend.services.vla_policies import python_for
        architecture = payload.get('architecture')
        if mode == 'predict':architecture = json.loads((Path(payload['model_path']) / 'policy.json').read_text())['config']['architecture']
        result = subprocess.run([python_for(architecture), str(WORKER), '--mode', mode], input=json.dumps(payload),
            text=True, capture_output=True, cwd=PROJECT_ROOT, env=processes.single_device_env(gpu_ids, payload.get('device', 'auto')), timeout=180)
        if result.returncode:
            raise ValueError(result.stderr[-3000:] or f'VLA {mode} worker exited {result.returncode}')
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or (mode == 'preflight' and not isinstance(response.get('ready'), bool)):
            raise ValueError('Invalid VLA worker response')
        return response
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f'VLA {mode} exceeded 180 seconds') from exc


@router.get('/policies')
def policy_catalog():
    from backend.services.vla_policies import catalog
    return {'policies':catalog()}


@router.get('/examples')
def examples():
    root = Path(__file__).resolve().parents[2] / 'examples' / 'vla'
    return {'examples': [{'domain': domain, 'dataset_path': str(root / domain / 'train.jsonl'),
                           'val_data_path': str(root / domain / 'validation.jsonl'), 'synthetic': True}
                         for domain in ('robotics', 'simulation', 'desktop')
                         if (root / domain / 'train.jsonl').is_file()]}


@router.post('/preflight')
def preflight(req: VLATrainingRequest):
    try:
        return probe('preflight', normalized(req), req.gpu_ids)
    except (OSError, ValueError) as exc:
        return {'ready': False, 'checks': [{'name': 'VLA preflight', 'status': 'error', 'detail': str(exc)}], 'sample': None}


@router.post('/start')
def start(req: VLATrainingRequest):
    try:
        config = normalized(req)
        import sys
        from backend.services.vla_policies import python_for
        python = python_for(req.architecture)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    run_id = 'vla_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    run = safe_id(RUNS_DIR, run_id)
    output = Path(req.output_dir).expanduser()
    output = output if output.is_absolute() else PROJECT_ROOT / output
    config.update(run_id=run_id, model_type='vla', started_at=datetime.now().isoformat(),
                  output_dir=str((output / run_id).resolve()), vla_worker_version=1)
    run.mkdir(parents=True, exist_ok=False)
    Path(config['output_dir']).mkdir(parents=True, exist_ok=False)
    atomic_json(run / 'config.json', config)
    atomic_json(run / 'metrics.json', {'status': 'initializing', 'current_step': 0})
    processes.launch(run, stage_for('vla', req.stage).command(python, run), cwd=PROJECT_ROOT, env=processes.single_device_env(req.gpu_ids, req.device))
    return {'run_id': run_id}


@router.get('/runs')
def runs():
    from backend.routes.training import list_runs
    return {'runs': [row for row in list_runs()['runs'] if row['stage'] == 'vla_sft']}


@router.post('/stop/{run_id}')
def stop(run_id: str):
    run = safe_id(RUNS_DIR, run_id)
    if not (run / 'config.json').is_file():
        raise HTTPException(404, 'Run not found')
    if json.loads((run / 'config.json').read_text()).get('stage') != 'vla_sft':
        raise HTTPException(400, 'Not a VLA run')
    processes.stop(run)
    return {'success': True}


class PredictRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    model_path: str
    instruction: str = Field(min_length=1, max_length=8192)
    state: list[float] = Field(default_factory=list, max_length=1024)
    image_base64: str = Field(max_length=20_000_000)
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    gpu_ids: list[int] = Field(default_factory=list, max_length=1)


@router.post('/predict')
def prediction(req: PredictRequest):
    try:
        payload = req.model_dump()
        payload['model_path'] = existing(req.model_path, 'policy', file=False)
        if any(value < 0 for value in req.gpu_ids):
            raise ValueError('GPU id must be nonnegative')
        return probe('predict', payload, req.gpu_ids)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc))


class EpisodeSource(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str = Field(max_length=128)
    horizon: int = Field(ge=1, le=256)
    instruction: str = Field(min_length=1, max_length=512)
    successful_only: bool = False


@router.post('/online-demonstrations')
def online_demonstrations(environment:str,seed:int=42):
    if not 0<=seed<2**31:
        raise HTTPException(400,'Invalid seed')
    try:
        return probe('demonstrations',dict(root=str(PROJECT_ROOT),environment=environment,seed=seed,
                                           architecture='native_vla',device='cpu'),[])
    except (ValueError,ImportError,RuntimeError,OSError) as exc:
        raise HTTPException(400,str(exc)) from exc


@router.post('/demonstrations')
def prepare_demonstrations(req: EpisodeSource):
    from backend.services.vla_sources import build
    try:
        return build(PROJECT_ROOT, **req.model_dump())
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
