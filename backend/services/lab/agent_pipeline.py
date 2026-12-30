"""One serial, owned SFT → GRPO → external evaluation workflow."""

from copy import deepcopy
from pathlib import Path
from shutil import disk_usage
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from backend.services.environments.demonstrations import export_train
from backend.services.environments.online import prepare_mix

from . import queue
from .series import data_snapshot


class Part(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scenario: str
    count: int = Field(ge=1, le=10000)
    validation: int = Field(ge=1, le=512)


class AgentPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    model_path: str = Field(min_length=1, max_length=2000)
    mix: list[Part] = Field(min_length=2, max_length=32)
    seed: int = Field(default=42, ge=0, lt=2**31)
    gpu: int = Field(default=0, ge=0)
    memory_gib: float = Field(default=8, gt=0, le=1024)
    backend: Literal['models-at-home', 'unsloth'] = 'models-at-home'
    precision: Literal['bf16', 'fp16'] = 'bf16'
    sft_steps: int = Field(default=40, ge=1, le=10000)
    sft_lr: float = Field(default=2e-4, gt=0, le=0.01)
    grpo_lr: float = Field(default=1e-5, gt=0, le=0.01)
    rounds: int = Field(default=3, ge=2, le=64)
    interval: int = Field(default=8, ge=1, le=10000)
    fade: bool = True
    replay: bool = True
    transfer: int = Field(default=3, ge=0, le=24)
    tasks: list[Literal['arc_easy', 'arc_challenge', 'hellaswag', 'winogrande', 'gsm8k']] = Field(
        default_factory=lambda: ['arc_challenge', 'hellaswag'], max_length=5
    )
    limit: int = Field(default=25, ge=1, le=10000)


def submit(root, req):
    from backend.routes.lab import BenchmarkRequest, benchmark_config
    from backend.routes.training import (
        _normalize_and_validate_training_config,
        training_python,
    )

    model = benchmark_config(
        BenchmarkRequest(model_path=req.model_path, tasks=req.tasks or ['arc_easy'])
    )
    folder = Path(model['model_path'])
    gpu = next((g for g in queue.resources()['gpus'] if g['id'] == req.gpu), None)
    if not gpu or gpu['total_gib'] < req.memory_gib:
        raise ValueError(
            'Selected GPU is unavailable or its total VRAM is below the admission threshold'
        )
    weights = sum(p.stat().st_size for p in folder.glob('*.safetensors')) or sum(
        p.stat().st_size for p in folder.glob('pytorch_model*.bin')
    )
    if disk_usage(root).free < 2 * weights:
        raise ValueError('Insufficient disk space for two merged models, before checkpoints')
    if req.tasks:
        from backend.services.benchmarking.runtime import runtime

        ready = runtime()
        if not ready['ready']:
            raise ValueError(ready['detail'])
    identifier = uuid4().hex
    prefix = 'Agent ' + identifier[:8]
    files = prepare_mix(root, [p.model_dump() for p in req.mix], req.seed, varied=True)
    demonstrations = export_train(files['train'])
    common = {
        'model_path': str(folder),
        'model_type': 'hf',
        'gpu_ids': [req.gpu],
        'training_mode': 'steps',
        'mixed_precision': req.precision,
        'seed': req.seed,
        'seq_len': 768,
        'tuning_method': 'lora',
        'use_lora': True,
        'lora_r': 8,
        'lora_alpha': 16,
        'lora_dropout': 0.0,
        'lora_target_modules': ['q_proj', 'v_proj'],
        'merge_lora': True,
        'gradient_accumulation': 1,
        'batch_size': 1,
        'log_every': 1,
        'use_flash_attention': False,
        'use_liger': False,
    }
    args = (0, req.memory_gib, 'cuda')
    rows = []

    def add(stage, options):
        name = f'{prefix} · {stage.upper()}'
        row = queue.prepare(
            'llm', dict(common, stage=stage, experiment_name=name, **options), name, *args
        )
        cfg = deepcopy(row['payload'])
        _normalize_and_validate_training_config(cfg)
        training_python(cfg)
        row.update(
            agent_pipeline=identifier,
            agent_stage=stage,
            series_files=data_snapshot(
                {'data_path': cfg['data_path'], 'val_data_path': files['validation']}
            ),
        )
        if rows:
            row.update(
                depends_on=rows[-1]['id'], snapshot='final', reason='Waiting for merged SFT weights'
            )
        rows.append(row)

    add(
        'sft',
        {
            'dataset_path': demonstrations,
            'training_backend': 'models-at-home',
            'sft_train_on_completions_only': True,
            'sft_data_format': 'chat',
            'sft_max_seq_length': 768,
            'max_steps': req.sft_steps,
            'warmup_steps': min(2, req.sft_steps - 1),
            'learning_rate': req.sft_lr,
            'save_every': req.sft_steps,
        },
    )
    steps = req.rounds * req.interval
    add(
        'grpo',
        {
            'dataset_path': files['train'],
            'val_data_path': files['validation'],
            'training_backend': req.backend,
            'max_steps': steps,
            'save_every': steps,
            'eval_steps': req.interval,
            'warmup_steps': 0,
            'learning_rate': req.grpo_lr,
            'grpo_algorithm': 'grpo',
            'grpo_group_size': 4,
            'grpo_prompt_batch_size': 1,
            'grpo_train_batch_size': 4,
            'grpo_max_prompts': steps,
            'grpo_reward_fn': 'exact_match',
            'grpo_max_new_tokens': 192,
            'grpo_temperature': 1.0,
            'policy_auto_scoring': True,
            'policy_curriculum': True,
            'policy_round_steps': req.interval,
            'policy_eval_limit': files['sizes']['validation'],
            'policy_turns': max(4, files['turns']),
            'policy_transfer_count': req.transfer,
            'policy_fade_demos': req.fade,
            'policy_error_replay': req.replay,
        },
    )
    if req.tasks:
        name = prefix + ' · Benchmark'
        row = queue.prepare(
            'benchmarking',
            {
                'name': name,
                'model_path': '<pending>',
                'tasks': req.tasks,
                'limit': req.limit,
                'num_fewshot': 0,
                'context_tokens': 2048,
                'max_new_tokens': 256,
                'seed': req.seed,
            },
            name,
            *args,
        )
        row.update(
            agent_pipeline=identifier,
            agent_stage='benchmark',
            depends_on=rows[-1]['id'],
            snapshot='final',
            gpu_id=req.gpu,
            reason='Waiting for merged GRPO weights',
        )
        rows.append(row)
    queue.enqueue_many(root, rows, activate=True)
    queue.start_scheduler(root)
    return {'pipeline_id': identifier, 'jobs': [r['id'] for r in rows]}
