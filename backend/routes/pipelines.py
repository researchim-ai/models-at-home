"""Training metadata and export endpoints shared across modalities."""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.routes.policy import SecondaryReward
from backend.services.rewards.blend import breakdown, supports

from backend.services.posttraining import catalog
from backend.services.rewards.registry import catalog as rewards
from backend.services.pipeline_notebook import build

router = APIRouter()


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


@router.get('/objectives')
def posttraining_objectives():
    return catalog()


@router.post('/notebook/{kind}')
def export_pipeline(kind: Literal['llm', 'vlm', 'vla'], config: dict):
    try:
        return build(kind, config)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
