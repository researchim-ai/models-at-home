"""Review a short LLM training plan, then recheck it immediately before launch."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.routes import training
from backend.services import quick_start

router = APIRouter()


class Recipe(BaseModel):
    model_config = ConfigDict(extra='forbid')
    recipe: Literal['chat', 'instruct', 'grpo']


class Plan(Recipe):
    model_path: str = Field(min_length=1, max_length=4096)
    dataset_path: str = Field(min_length=1, max_length=4096)
    steps: int = Field(default=20, ge=1, le=500)
    gpu: int | None = Field(default=None, ge=0)


class Launch(Plan):
    id: str = Field(min_length=64, max_length=64)


@router.post('/example')
def example(req: Recipe):
    return {'path': quick_start.example(training.PROJECT_ROOT, req.recipe)}


@router.post('/plan')
def review(req: Plan):
    try:
        plan = quick_start.build(training.PROJECT_ROOT, req)
        cfg = training.TrainingRequest.model_validate(plan['config']).model_dump()
        training._normalize_and_validate_training_config(cfg)
        training.training_python(cfg)
        return plan
    except quick_start.Problem as exc:
        return {'issue': exc.code, 'line': exc.line}
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post('/start')
def start(req: Launch):
    plan = review(req)
    if plan.get('issue') or req.id != plan['id']:
        raise HTTPException(409, plan.get('issue') or 'changed')
    return training.start_training(training.TrainingRequest.model_validate(plan['config']))
