"""Validate and freeze native LLM and VLM stages before submitting or exporting a workflow."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.routes import training
from backend.routes.policy import ObjectiveId, SecondaryReward
from backend.services import quick_start
from backend.services.posttraining import objective
from backend.services.rewards.recipe import Recipe

from .workflow_benchmark import Benchmark, check_runtime
from .workflow_data import prepare


class Workflow(BaseModel):
    model_config = ConfigDict(extra='forbid')
    modality: Literal['llm', 'vlm'] = 'llm'
    backend: Literal['transformers', 'unsloth'] = 'transformers'
    benchmark: Benchmark | None = None
    model_path: str = Field(min_length=1, max_length=4096)
    dataset_path: str = Field(default='', max_length=4096)
    generator: Literal[
        'multiplication',
        'colors',
        'counting',
        'gcd',
        'lcm',
        'chain_sum',
        'leg_counting',
        'letter_counting',
        'basic_arithmetic',
    ] = 'multiplication'
    examples: int = Field(default=64, ge=4, le=4096)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    gpu: int | None = Field(default=None, ge=0)
    sft_steps: int = Field(default=5, ge=0, le=500)
    policy_steps: int = Field(default=5, ge=0, le=500)
    holdout: int = Field(default=8, ge=0, le=128)
    algorithm: ObjectiveId = 'grpo'
    reward: str = 'exact_match'
    secondary: SecondaryReward | None = None
    recipe: Recipe | None = None
    sft_lr: float = Field(default=2e-4, gt=0, le=0.01)
    policy_lr: float = Field(default=1e-5, gt=0, le=0.01)


def workflow_request(raw):
    from .workflow_action import ActionWorkflow

    if isinstance(raw, dict) and raw.get('modality') == 'vla':
        return ActionWorkflow.model_validate(raw)
    return Workflow.model_validate(raw)


def review(req):
    if req.modality == 'vla':
        from .workflow_action import review_action

        return review_action(req)
    root = training.PROJECT_ROOT
    vision = req.modality == 'vlm'
    if vision != (req.generator in ('colors', 'counting')):
        raise ValueError('Choose a visual generator or a VLM file for image training')
    if req.dataset_path and req.generator not in ('multiplication', 'colors'):
        raise ValueError('Choose a file or a generated dataset')
    if not (req.sft_steps or req.policy_steps):
        raise ValueError('Enable SFT or post-training')
    if req.policy_steps and objective(req.algorithm).mode != 'rollout':
        raise ValueError('Choose an objective for sampled answers.')
    plan = {
        'modality': req.modality,
        'dataset_path': '',
        'examples': req.examples,
        'generator': req.generator,
        'seed': req.seed,
        'holdout': req.holdout,
        'stages': {},
    }
    if req.benchmark:
        if vision:
            raise ValueError('Text benchmarks require an LLM')
        check_runtime()
        plan['benchmark'] = req.benchmark.model_dump()
    if req.dataset_path:
        path = (root / Path(req.dataset_path).expanduser()).resolve()
        if path.suffix.lower() != '.jsonl' or not path.is_file() or path.stat().st_size > 16 * 1024**2:
            raise ValueError('Select a .jsonl file up to 16 MiB')
        with path.open('rb') as stream:
            plan.update(
                dataset_path=str(path), dataset_sha=hashlib.file_digest(stream, 'sha256').hexdigest()
            )
    stages = {}
    disk = 0
    peak = 0
    gpu = req.gpu
    with TemporaryDirectory() as name:
        folder = Path(name)
        summary = prepare(plan, folder)
        plan['split_sha'] = summary['split_sha']
        for stage, steps in [('sft', req.sft_steps), ('grpo', req.policy_steps)]:
            if not steps:
                continue
            opts = SimpleNamespace(
                model_path=req.model_path,
                dataset_path=str(folder / f'{stage}.jsonl'),
                steps=steps,
                gpu=gpu,
                recipe='chat' if stage == 'sft' else 'grpo',
            )
            info = quick_start.build(root, opts, vision=vision)
            if info['issue']:
                raise quick_start.Problem(info['issue'])
            gpu = info['gpu']['id']
            peak = max(peak, info['memory'][1])
            disk += info['disk']
            cfg = info['config']
            cfg.update(seed=req.seed, learning_rate=req.sft_lr if stage == 'sft' else req.policy_lr)
            if vision:
                from backend.routes.vlm import VLMTrainingRequest

                cfg = {k: v for k, v in cfg.items() if k in VLMTrainingRequest.model_fields}
                cfg.update(
                    stage='vlm_' + stage,
                    training_backend=req.backend,
                    min_pixels=4096,
                    max_pixels=65536,
                    enable_thinking=False,
                    deterministic_training=True,
                    freeze_vision_tower=True,
                    freeze_projector=True,
                    gradient_checkpointing=True,
                    grpo_max_new_tokens=64,
                    grpo_group_size=4,
                )
            elif req.backend == 'unsloth':
                cfg['training_backend'] = 'unsloth'
                if stage == 'sft':
                    cfg['sft_train_on_completions_only'] = False
            if stage == 'grpo':
                cfg.update(
                    grpo_algorithm=req.algorithm,
                    grpo_reward_fn=req.reward,
                    grpo_secondary_reward=req.secondary.model_dump() if req.secondary else None,
                    grpo_reward_recipe=req.recipe.model_dump() if req.recipe else None,
                )
            stages[stage] = cfg
        if info['disk_free'] is not None and disk > info['disk_free']:
            raise quick_start.Problem('disk')
        if any(c['tuning_method'] == 'qlora' for c in stages.values()):
            for cfg in stages.values():
                cfg['tuning_method'] = 'qlora'
        configs = {}
        for stage, cfg in stages.items():
            if vision:
                from backend.routes import vlm

                normalized = vlm.VLMTrainingRequest.model_validate(cfg).model_dump()
                vlm._normalize_and_validate_vlm_config(normalized)
                vlm.vlm_python()
            else:
                normalized = training.TrainingRequest.model_validate(cfg).model_dump()
                training._normalize_and_validate_training_config(normalized)
                training.training_python(normalized)
            configs[stage] = normalized
            plan['model_path'] = cfg['model_path']
            plan['stages'][stage] = {
                k: v
                for k, v in cfg.items()
                if k
                not in ('model_path', 'base_model_path', 'dataset_path', 'grpo_dataset_path', 'seed')
            }
    model = Path(plan['model_path'])
    files = quick_start.inspect_model(model, vision=vision)['files']
    files.extend(
        quick_start.signature(p)
        for p in sorted(model.iterdir())
        if p.is_file() and p.suffix in ('.json', '.model', '.jinja', '.txt')
    )
    signature = hashlib.sha256(
        json.dumps([plan, files], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    result = {
        'id': signature,
        'data': summary,
        'gpu': info['gpu'],
        'memory': peak,
        'disk': round(disk, 2),
        'method': cfg['tuning_method'],
        'stages': ['data', *stages]
        + (['evaluate'] if req.holdout else [])
        + (['benchmark'] if req.benchmark else []),
    }
    return result, plan, configs
