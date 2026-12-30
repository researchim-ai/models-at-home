"""One native VLA job keeps the same policy and optimizer across BC and online GRPO."""

import hashlib
import json
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.routes import vla
from backend.services import processes


class ActionWorkflow(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    modality: Literal['vla']
    environment: Literal[
        'grid', 'FetchReach-v4', 'FetchPush-v4', 'FetchPickAndPlace-v4', 'FetchSlide-v4'
    ]
    device: Literal['cpu', 'cuda'] = 'cpu'
    gpu: int = Field(default=0, ge=0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    demonstrations: int = Field(default=64, ge=4, le=128)
    policy_lr: float = Field(default=0.0001, gt=0, le=0.01)
    sft_steps: int = Field(default=150, ge=1, le=500)
    policy_steps: int = Field(default=10, ge=1, le=500)
    learning_rate: float = Field(default=0.001, gt=0, le=0.01)
    horizon: int = Field(default=16, ge=1, le=64)
    group: int = Field(default=4, ge=2, le=16)
    episodes: int = Field(default=8, ge=1, le=16)


def review_action(req):
    from importlib.util import find_spec

    from backend.services import quick_start
    from backend.services.vla_online import INSTRUCTIONS

    grid = req.environment == 'grid'
    if not grid and not all(find_spec(p) for p in ('gymnasium_robotics', 'mujoco')):
        raise ValueError('Fetch requires gymnasium-robotics and mujoco. Choose Grid for local training.')
    gpu = {'id': req.gpu, 'name': 'CPU', 'free': 0}
    if req.device == 'cuda':
        match = next(
            (x for x in quick_start.hardware(vla.PROJECT_ROOT)['gpus'] if x['id'] == req.gpu), None
        )
        if not match or match['free_gib'] is None:
            raise quick_start.Problem('gpu')
        if match['free_gib'] < 1:
            raise quick_start.Problem('memory')
        gpu.update(name=match['name'], free=match['free_gib'])
    cfg = vla.VLATrainingRequest(
        online_env=req.environment,
        online_learning_rate=req.policy_lr,
        online_after=req.sft_steps,
        online_group=req.group,
        online_horizon=req.horizon,
        online_eval=req.episodes,
        compare_initial=True,
        domain='simulation' if grid else 'robotics',
        action_type='discrete' if grid else 'continuous',
        action_horizon=1,
        action_dim=4,
        state_dim=4 if grid else 13 if req.environment == 'FetchReach-v4' else 28,
        seed=req.seed,
        device=req.device,
        gpu_ids=[req.gpu],
        mixed_precision='no',
        learning_rate=req.learning_rate,
        max_steps=req.sft_steps + req.policy_steps,
        save_every=req.sft_steps + req.policy_steps,
        eval_every=req.sft_steps + req.policy_steps,
    ).model_dump()
    plan = {
        'modality': 'vla',
        'model_path': 'Native VLA',
        'dataset_path': '',
        'demonstrations': req.demonstrations,
        'seed': req.seed,
        'stages': {'action': cfg},
    }
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    reserved = (req.demonstrations + 3) // 4
    data = {
        'train': req.demonstrations - reserved,
        'test': reserved,
        'prompt': INSTRUCTIONS[req.environment],
    }
    summary = {
        'id': signature,
        'gpu': gpu,
        'data': data,
        'stages': ['data', 'sft', 'grpo', 'evaluate'],
        'method': 'full',
    }
    return summary, plan, plan['stages']


def execute_action(plan, folder, completed, publish, check):
    from backend.services.vla_data import Demonstrations
    from backend.services.vla_online import demonstrations

    stage = 'data'
    try:
        publish(stage)
        cfg = plan['stages']['action']
        paths = demonstrations(
            folder, cfg['online_env'], plan['seed'], episodes=plan.get('demonstrations')
        )
        request = vla.VLATrainingRequest.model_validate(
            {**cfg, **paths, 'experiment_name': f'Pipeline {folder.name[:8]} · VLA'}
        )
        normalized = vla.normalized(request)
        counts = [
            len(Demonstrations(normalized[key], normalized).rows)
            for key in ('data_path', 'val_data_path')
        ]
        completed['data'] = {'train': counts[0], 'test': counts[1], 'dataset': paths['dataset_path']}
        if check:
            print('Validated demonstrations', completed['data'])
            return
        stage = 'sft'
        publish(stage)
        run_id = vla.start(request)['run_id']
        run = vla.RUNS_DIR / run_id
        output = Path(json.loads((run / 'config.json').read_text())['output_dir'])
        boundary = request.online_after
        last = None
        while True:
            running = processes.is_running(run)
            m = json.loads((run / 'metrics.json').read_text())
            n = m.get('current_step', 0)
            history = m.get('online_evaluation', [])
            loss = m.get('loss_history', [])
            if n >= boundary and any(h['step'] == boundary for h in history):
                completed['sft'] = {
                    'run_id': run_id,
                    'step': boundary,
                    'total': boundary,
                    'loss': loss[boundary - 1] if len(loss) >= boundary else None,
                }
                stage = 'grpo'
            current = {
                'run_id': run_id,
                'step': n if stage == 'sft' else n - boundary,
                'total': boundary if stage == 'sft' else request.max_steps - boundary,
                'loss': m.get('current_loss'),
            }
            if current != last:
                publish(stage, current)
                last = current
            if not running:
                break
            time.sleep(0.25)
        if m.get('status') != 'completed':
            raise RuntimeError(
                m.get('error')
                or (run / 'stderr.log').read_text(errors='replace')[-1600:]
                or 'VLA training interrupted'
            )
        if not (output / 'final_model' / 'policy.safetensors').is_file():
            raise ValueError('Missing final native policy')
        completed['grpo'] = {
            **current,
            'max_grad_norm': max(m.get('grad_norm_history', [])[boundary:], default=None),
            'policy': str(output / 'final_model'),
            'group': m.get('online_group_report'),
        }
        stage = 'evaluate'
        publish(stage)
        if [row['step'] for row in history] != [0, boundary, request.max_steps]:
            raise ValueError('Missing simulator evaluations')
        completed[stage] = {
            'episodes': history,
            'dataset_accuracy': m.get('action_accuracy'),
            'dataset_mae': m.get('action_mae'),
        }
        publish(stage, status='completed')
        print('Simulator evaluation', history)
    except BaseException as exc:
        publish(stage, status='error', error=str(exc)[-1800:])
        raise
