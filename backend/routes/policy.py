"""Shared LLM and VLM request contract for registered objectives."""
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from backend.services.posttraining import objective
from backend.services.rewards.registry import validate


class NGUSettings(BaseModel):
    ngu_continue_prob: float = Field(default=.95, ge=0, le=1, allow_inf_nan=False)
    ngu_threshold: float = Field(default=.5, allow_inf_nan=False)
    ngu_max_rounds: int = Field(default=8, ge=1, le=64)
    ngu_max_age: int = Field(default=4, ge=1, le=16)
    ngu_token_budget: int = Field(default=16384, ge=2, le=262144)


class PolicySettings(NGUSettings):
    galore_rank: int = Field(default=64, ge=1, le=4096)
    galore_gap: int = Field(default=200, ge=1, le=100000)
    galore_scale: float = Field(default=1.0, gt=0, le=100)
    muon_lr: float = Field(default=0.02, gt=0, le=1)
    muon_adjust_lr_fn: Literal['original', 'match_rms_adamw'] = 'original'

    peft_variant: str = 'lora'
    adalora_target_r: int = Field(default=4, ge=1, le=512)
    loraplus_ratio: float = Field(default=16., gt=1, le=128, allow_inf_nan=False)

    policy_params: dict[str, Annotated[float, Field(allow_inf_nan=False, strict=True)]] = Field(default_factory=dict, max_length=64)
    policy_record_observations: bool = False
    policy_curriculum: bool = False
    policy_auto_scoring: bool = False
    policy_token_budget: int = Field(default=0, ge=0, le=10**12)
    policy_save_best: bool = False
    policy_patience: int = Field(default=0, ge=0, le=10000)
    policy_min_delta: float = Field(default=0, ge=0, allow_inf_nan=False)
    val_data_path: str = ''
    eval_steps: int = Field(default=0, ge=0)
    policy_eval_limit: int = Field(default=16, ge=1, le=512)
    policy_eval_threshold: float = Field(default=.5, allow_inf_nan=False)


def validate_holdout(config):
    from pathlib import Path
    budget = config.get('policy_token_budget', 0)
    if not (budget or config.get('val_data_path') or config.get('policy_save_best') or config.get('policy_patience')):
        return
    if budget and budget < config['grpo_group_size']:
        raise ValueError('Token budget must allow at least one group')
    if config.get('policy_patience') and not config.get('eval_steps'):
        raise ValueError('Early stopping requires a positive evaluation interval')
    if config.get('llm_grpo_worker_version') == 0 or config.get('architecture') == 'blueprint_vlm':
        raise ValueError('Validation requires a native single-device policy worker')
    if objective(config['grpo_algorithm']).mode not in ('rollout', 'online'):
        raise ValueError('Held-out reward evaluation requires a generation-based objective')
    if not config.get('val_data_path'):
        if config.get('policy_save_best') or config.get('policy_patience'):
            raise ValueError('Best model and early stopping require a validation dataset')
        return
    path = Path(config['val_data_path'])
    if not path.is_file() or not path.stat().st_size:
        raise ValueError('Validation requires a nonempty JSONL file')
    if path.samefile(config['data_path']):
        raise ValueError('Training and validation must use separate files')


class SecondaryReward(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    percent: int = Field(strict=True, ge=1, le=99)


def canonical_name(value: str) -> str:
    return objective(value).id


TextReward = Annotated[str, AfterValidator(lambda value: validate('llm', value))]
VisionReward = Annotated[str, AfterValidator(lambda value: validate('vlm', value))]
ObjectiveId = Annotated[str, AfterValidator(canonical_name)]


def apply_policy_defaults(values: dict, *, vision: bool = False) -> None:
    name = values.get('grpo_algorithm')
    if not isinstance(name, str):
        return
    policy = objective(name)
    for field in policy.controls:
        values.setdefault(field['key'], field['default'])
    if policy.loss_factory is not None or (vision and policy.base == 'dapo'):
        values.setdefault('grpo_clip_eps_low', policy.clip_low)
        values.setdefault('grpo_clip_eps_high', policy.clip_high)
        values.setdefault('grpo_kl_weight', policy.text_kl)


def validate_native_policy(config: dict) -> None:
    secondary = config.get('grpo_secondary_reward')
    if config.get('grpo_reward_recipe') and (secondary or config.get('grpo_reward_fn') != 'exact_match'):
        raise ValueError('Reward Lab replaces the single reward and secondary mixture')
    if secondary is not None:
        from backend.services.rewards.blend import validate_blend
        validate_blend('llm' if config['stage'] == 'grpo' else 'vlm', config['grpo_reward_fn'], secondary)
    policy = objective(config.get('grpo_algorithm', 'grpo'))
    if config.get('policy_curriculum') and policy.id != 'grpo':
        raise ValueError('Adaptive task sampling requires native GRPO')
    policy.resolve(config.get('policy_params', {}))
    if policy.retry and config['ngu_token_budget'] < config['grpo_group_size']:
        raise ValueError('NGU token budget needs at least one token per response in a group')
    if policy.base == 'sdpo' and (
        config.get('sdpo_ema_rate') or config.get('sdpo_full_logit_distillation')
        or config.get('sdpo_distillation_topk') is not None
    ):
        raise ValueError('Native SDPO uses selected-token distillation without EMA, full logits or top-k')
