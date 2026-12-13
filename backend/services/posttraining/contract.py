"""Trusted native policy extensions. Import torch only inside workers (Unsloth first)."""
from dataclasses import dataclass
from typing import Callable, Literal
import math
import re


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

    def __post_init__(self):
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
