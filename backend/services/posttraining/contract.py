"""Trusted native policy extensions. Import torch only inside workers (Unsloth first)."""
from dataclasses import dataclass
from typing import Callable, Literal
import math
import re

from ..lesson import Guide


@dataclass(frozen=True)
class Scalar:
    key: str
    label: str
    label_ru: str
    default: float
    min: float
    max: float
    step: float

    def __post_init__(self):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', self.key) or self.key in ('constructor', 'prototype'):
            raise ValueError('Invalid policy parameter name')
        if not self.label.strip() or not self.label_ru.strip():
            raise ValueError('Policy parameters require both labels')
        if (not all(math.isfinite(x) for x in (self.min, self.max, self.default, self.step))
                or not self.min <= self.default <= self.max or not 0 < self.step <= self.max - self.min):
            raise ValueError('Invalid policy parameter range')


@dataclass(frozen=True)
class Objective:
    id: str
    label: str
    description: str
    description_ru: str
    base: Literal['grpo', 'drgrpo', 'dapo', 'sdpo'] = 'grpo'
    advantage: Callable | None = None  # (group_rewards, rl_config) -> tensor
    loss_factory: Callable | None = None  # (model, rl_config) -> callable
    version: int = 1
    text_kl: float = 0.0
    clip_high: float = 0.2
    example_ru: str = 'Измените оценки одного промпта и сравните преимущества в шаге проверки.'
    clip_low: float = 0.2
    paper: str = ''
    guide: Guide | None = None
    example_rewards: tuple[float, ...] = (0., 1., 1., 3.)

    # Specialized trainer features are opt-in. Plain extensions inherit the standard loop.
    parameters: tuple[Scalar, ...] = ()
    retry: bool = False
    lookup: bool = False
    prefetch: bool = False
    clipping: Literal['token', 'sequence', 'smooth'] = 'token'

    def resolve(self, values):
        result = {field.key: field.default for field in self.parameters}
        if set(values) - result.keys():
            raise ValueError(f'Unknown parameter for {self.id}')
        for field in self.parameters:
            value = values.get(field.key, field.default)
            if not field.min <= value <= field.max:
                raise ValueError(f'{field.key} must be in [{field.min}, {field.max}]')
            result[field.key] = float(value)
        return result

    def example_row(self, kind):
        row = {'prompt': 'What color is the sky?'}
        if kind == 'vlm':
            row['image'] = 'sky.jpg'
        if self.mode == 'teacher':
            row['teacher_response'] = 'Blue'
        elif self.mode == 'pairs':
            row.update(chosen='Blue', rejected='Green')
        else:
            row['answer'] = 'Blue'
        return row

    @property
    def controls(self):
        if self.mode not in ('pairs', 'online'):
            return []
        factory = self.loss_factory
        fields = [dict(key='preference_beta', label=factory.beta_label, default=factory.beta,
                       min=.01, max=factory.beta_max, step=.01)]
        if factory.uses_margin:
            fields.append(dict(key='preference_margin', label='γ', default=factory.margin,
                               min=0, max=10, step=.05))
        return fields

    @property
    def mode(self):
        return getattr(self.loss_factory, 'mode', 'rollout')

    @property
    def needs_reference(self):
        return getattr(self.loss_factory, 'reference', False)

    def __post_init__(self):
        if len({field.key for field in self.parameters}) != len(self.parameters):
            raise ValueError('Duplicate policy parameter')
        if len(self.example_rewards) < 2 or not all(math.isfinite(x) for x in self.example_rewards):
            raise ValueError('Provide two or more finite example rewards')
        if not 0 < self.clip_low < 1:
            raise ValueError('Invalid lower clipping range')
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', self.id) or self.id == 'drgrpo':
            raise ValueError(f'Invalid or reserved objective id: {self.id}')
        if self.base not in ('grpo', 'drgrpo', 'dapo', 'sdpo'):
            raise ValueError(f'Unsupported policy base: {self.base}')
        if type(self.version) is not int or self.version < 1:
            raise ValueError('Objective version must be a positive integer')
        if not math.isfinite(self.text_kl) or self.text_kl < 0 or not math.isfinite(self.clip_high) or self.clip_high <= 0:
            raise ValueError('Invalid policy defaults')
        if any(hook is not None and not callable(hook) for hook in (self.advantage, self.loss_factory)):
            raise ValueError('Expected callable policy hooks')

    @property
    def native_only(self):
        return (self.advantage is not None or self.loss_factory is not None
                or self.id != ('dr_grpo' if self.base == 'drgrpo' else self.base))

    def loss(self, model, rl):
        if self.loss_factory:
            return self.loss_factory(model, rl)
        from homellm.training.rl.loss import create_loss_function
        return create_loss_function(model, rl)

    def advantages(self, rewards, rl):
        import torch
        if self.advantage:
            result = self.advantage(rewards.detach().clone(), rl)
        else:
            from homellm.training.rl.loss import compute_advantages
            result = compute_advantages(rewards, use_std_normalization=rl.use_std_normalization)
        if (not isinstance(result, torch.Tensor) or result.shape != rewards.shape
                or result.device != rewards.device or not result.is_floating_point()
                or not torch.isfinite(result).all()):
            raise ValueError(f'{self.id}: invalid group advantages')
        return result.detach()


class ResponseLoss:
    """One equally weighted scalar per response, plus optional per-response reference KL."""

    def __init__(self, model, rl):
        self.rl = rl

    def surrogate(self, delta, advantage, mask):
        raise NotImplementedError

    def __call__(self, log_probs, experience):
        from homellm.training.rl.loss import approx_kl_divergence, masked_mean

        mask = experience.action_mask
        delta = log_probs.float() - experience.action_log_probs.detach().float()
        advantage = experience.advantages.detach().float().reshape(-1, 1)
        if delta.ndim != 2 or len(advantage) != len(delta):
            raise ValueError('Expected one advantage per response')
        if mask is not None:
            delta = delta.masked_fill(~mask.bool(), 0)
        loss = self.surrogate(delta, advantage, mask).mean()
        kl_mean = 0.0
        if self.rl.kl_weight > 0:
            ref = experience.log_probs_ref
            if ref is None:
                raise ValueError('Reference probabilities required when KL is enabled')
            kl = approx_kl_divergence(log_probs, ref.detach(), mask)
            penalty = masked_mean(kl, mask, dim=-1).mean()
            loss = loss + self.rl.kl_weight * penalty
            kl_mean = penalty.detach()
        return loss, {'kl_mean': kl_mean}
