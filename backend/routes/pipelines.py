"""Training metadata and export endpoints shared across modalities."""
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.routes.policy import SecondaryReward
from backend.services.rewards.calibration import Calibration, fit
from backend.services.rewards.recipe import Recipe, inspect_batch
from backend.services.rewards.blend import breakdown, supports

from backend.services.posttraining import catalog
from backend.services.posttraining.playground import Experiment
from backend.services.rewards.registry import catalog as rewards
from backend.services.pipeline_notebook import build

from backend.routes.distillation import router as distillation_router
from backend.routes.selection import router as selection_router

from backend.services.peft_methods import catalog as adapter_catalog

router = APIRouter()
router.get('/adapters')(adapter_catalog)


@router.get('/optimizers')
def optimizer_methods():
    from backend.services.optimizer_methods import METHODS
    return [dict(id=key, label=name, url=url, en=guide.localized('en'), ru=guide.localized('ru'))
            for key, (name, url, guide) in METHODS.items()]



router.include_router(distillation_router, prefix='/distillation')
router.include_router(selection_router, prefix='/selection')


@router.get('/rewards/{kind}')
def reward_options(kind: Literal['llm', 'vlm']):
    return [dict(row, mixable=supports(kind, row['id'])) for row in rewards(kind)]


class RewardExample(BaseModel):
    primary: str
    secondary: SecondaryReward | None = None
    answer: str = Field(max_length=8192)
    reference: str = Field(min_length=1, max_length=8192)


@router.post('/rewards/{kind}/preview')
def preview_reward(kind: Literal['llm', 'vlm'], example: RewardExample):
    try:
        return breakdown(kind, **example.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class LabSample(BaseModel):
    answer: str = Field(max_length=8192)
    reference: str = Field(max_length=8192)


class LabRequest(BaseModel):
    recipe: Recipe
    samples: list[LabSample] = Field(min_length=1, max_length=64)


@router.post('/rewards/{kind}/lab')
def inspect_reward(kind: Literal['llm', 'vlm'], request: LabRequest):
    try:
        return inspect_batch(kind, request.recipe, request.samples)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post('/rewards/{kind}/calibrate')
def calibrate_reward(kind: Literal['llm', 'vlm'], request: Calibration):
    try:
        return fit(kind, request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get('/guides')
def training_guides():
    from backend.services.diffusion.guides import GUIDES as diffusion
    from backend.services.trainers.stage_guides import GUIDES as stages
    from backend.services.vla_guides import GUIDES as vla, OFFLINE
    from backend.services.world_guides import GUIDES as world

    return {
        area: {key: dict(label=label, en=guide.localized('en'), ru=guide.localized('ru'),
                         **(dict(paper='https://arxiv.org/abs/'+OFFLINE[key][0], actions=OFFLINE[key][1])
                            if area == 'vla' and key in OFFLINE else {}))
               for key, (label, guide) in entries.items()}
        for area, entries in dict(stages=stages, diffusion=diffusion, vla=vla, world=world).items()
    }


@router.get('/objectives')
def posttraining_objectives():
    return catalog()


@router.post('/notebook/{kind}')
def export_pipeline(kind: Literal['llm', 'vlm', 'vla', 'diffusion', 'distillation', 'selection', 'world', 'workflow'], config: dict,
                    run_all: bool = False, include_data: bool = False):
    try:
        return build(kind, config, run_all=run_all, include_data=include_data)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


_playground_slots = BoundedSemaphore(1)


@router.post('/playground')
def playground(request: Experiment):
    import json
    import os
    import subprocess
    import sys
    from backend.paths import runtime_pythonpath

    if not _playground_slots.acquire(blocking=False):
        raise HTTPException(429, 'A playground calculation is already running')
    try:
        job = subprocess.run(
            [sys.executable, '-m', 'backend.services.posttraining.playground'],
            input=request.model_dump_json(), text=True, capture_output=True, timeout=60,
            env=dict(os.environ, PYTHONPATH=runtime_pythonpath(os.getenv('PYTHONPATH', '')),
                     CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'),
        )
        if job.returncode:
            raise HTTPException(500, job.stderr.strip().splitlines()[-1][:400] if job.stderr.strip() else 'CPU calculation failed')
        return json.loads(job.stdout)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(408, 'CPU calculation timed out') from exc
    finally:
        _playground_slots.release()
