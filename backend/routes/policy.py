"""Shared LLM and VLM request contract for registered objectives."""
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from backend.services.posttraining import objective
from backend.services.rewards.registry import validate


class SecondaryReward(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    percent: int = Field(strict=True, ge=1, le=99)


def canonical_name(value: str) -> str:
    return objective(value).id


TextReward = Annotated[str, AfterValidator(lambda value: validate('llm', value))]
VisionReward = Annotated[str, AfterValidator(lambda value: validate('vlm', value))]
ObjectiveId = Annotated[str, AfterValidator(canonical_name)]


def validate_native_policy(config: dict) -> None:
    secondary = config.get('grpo_secondary_reward')
    if secondary is not None:
        from backend.services.rewards.blend import validate_blend
        validate_blend('llm' if config['stage'] == 'grpo' else 'vlm', config['grpo_reward_fn'], secondary)
    policy = objective(config.get('grpo_algorithm', 'grpo'))
    if policy.base == 'sdpo' and (
        config.get('sdpo_ema_rate') or config.get('sdpo_full_logit_distillation')
        or config.get('sdpo_distillation_topk') is not None
    ):
        raise ValueError('Native SDPO uses selected-token distillation without EMA, full logits or top-k')
