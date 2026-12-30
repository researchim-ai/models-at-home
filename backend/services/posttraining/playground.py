"""A bounded CPU experiment using the registered objective and the trainer's actual loss."""
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .registry import objective

Score = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]
Length = Annotated[int, Field(ge=1, le=64)]


class Experiment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    advantages_only: bool = False
    methods: list[str] = Field(min_length=1, max_length=4)
    rewards: list[Score] = Field(min_length=1, max_length=16)
    lengths: list[Length] = Field(min_length=1, max_length=16)
    parameters: dict[str, dict[str, Score]] = Field(default_factory=dict, max_length=4)
    focus: int = Field(default=0, ge=0, le=15)
    delta: float = Field(default=0, ge=-1, le=1)
    spread: float = Field(default=0, ge=0, le=.9)
    reference_delta: float = Field(default=0, ge=-1, le=1)
    kl: float | None = Field(default=None, ge=0, le=10)
    clip: float | None = Field(default=None, ge=.00001, le=.99)
    threshold: Score = .5
    expired: int = Field(default=0, ge=0, le=10000)
    beta: float | None = Field(default=None, ge=.01, le=10)
    margin: float | None = Field(default=None, ge=0, le=10)

    @model_validator(mode='after')
    def compatible(self):
        policies = [objective(name) for name in self.methods]
        if len(set(p.id for p in policies)) != len(policies) or len({p.mode for p in policies}) != 1:
            raise ValueError('Choose distinct methods with the same data mode')
        if self.advantages_only and policies[0].mode != 'rollout':
            raise ValueError('Group advantages require rollout algorithms')
        self.methods = [p.id for p in policies]
        if set(self.parameters) - set(self.methods):
            raise ValueError('Parameters must belong to selected methods')
        for method in policies:
            method.resolve(self.parameters.get(method.id, {}))
        n = len(self.rewards)
        if n != len(self.lengths) or self.focus >= n:
            raise ValueError('Specify one length per response and a valid focus index')
        size = {'pairs': 2, 'teacher': 1}.get(policies[0].mode)
        if (size and n != size) or (not size and n < 2):
            raise ValueError('Expected one teacher answer, one ordered pair, or a group of 2–16')
        return self


def simulate(spec):
    import torch
    from types import SimpleNamespace
    from backend.services.trainers.policy import native_config
    from .algorithms.ngu import anchored_advantages

    rewards = torch.tensor(spec.rewards, dtype=torch.float32)
    rows = len(rewards)
    width = max(spec.lengths)
    mask = (torch.arange(width)[None] < torch.tensor(spec.lengths)[:, None]).float()
    old = torch.full_like(mask, -2.)
    reference = old + spec.reference_delta
    offsets = torch.zeros_like(old)
    # Opposite shifts leave the mean log ratio unchanged but change individual token ratios.
    for i, size in enumerate(spec.lengths):
        if size > 1:
            offsets[i, :size] = torch.linspace(-spec.spread, spec.spread, size)
    results = []
    for name in spec.methods:
        policy = objective(name)
        rollout = policy.mode == 'rollout'
        indices = list(range(rows))
        if policy.mode == 'online':
            if rewards.max() == rewards.min():
                results.append(dict(id=policy.id, skipped='tie'))
                continue
            indices = [int(rewards.argmax()), int(rewards.argmin())]
        cfg = dict(policy_params=spec.parameters.get(name, {}), grpo_algorithm=policy.id, grpo_group_size=max(rows, 2),
                   grpo_max_new_tokens=width, grpo_temperature=1.,
                   grpo_clip_eps_low=spec.clip or policy.clip_low,
                   grpo_clip_eps_high=spec.clip or policy.clip_high,
                   grpo_kl_weight=policy.text_kl if spec.kl is None else spec.kl,
                   ngu_threshold=spec.threshold, preference_beta=spec.beta, preference_margin=spec.margin)
        rl = native_config(cfg)
        advantage = policy.advantages(rewards, rl) if rollout else torch.zeros_like(rewards)
        if policy.retry and spec.expired:
            advantage = anchored_advantages(rewards >= spec.threshold, rows + spec.expired)
        if spec.advantages_only:
            results.append(dict(id=policy.id, advantages=advantage.tolist()))
            continue
        batch = SimpleNamespace(action_log_probs=old[indices], log_probs_ref=reference[indices],
                                advantages=advantage[indices, None], action_mask=mask[indices])
        extras = {}
        if policy.base == 'sdpo':
            extras.update(teacher_log_probs=old + .1, distillation_mask=torch.ones(rows))
        loss_fn = policy.loss(None, rl)

        def evaluate(delta):
            current = old + offsets
            current[spec.focus] += delta
            current.requires_grad_()
            loss, _ = loss_fn(current[indices], batch, **extras)
            grad, = torch.autograd.grad(loss, current)
            if not torch.isfinite(loss) or not torch.isfinite(grad).all():
                raise ValueError('Non-finite objective or gradient')
            return loss.item(), grad

        loss, grad = evaluate(spec.delta)
        curve = []
        # Include the narrow GSPO clipping region as well as the full sweep.
        grid = {i / 20 for i in range(-20, 21)} | {spec.delta, -.001, -.0005, .0005, .001}
        for x in sorted(grid):
            y, gradient = evaluate(x)
            curve.append(dict(x=x, loss=y, gradient=gradient[spec.focus].sum().item()))
        results.append(dict(id=policy.id, loss=loss, indices=indices, curve=curve,
                            clip=[rl.clip_eps_low, rl.clip_eps_high] if rollout and policy.clipping != 'smooth' else None,
                            kl=rl.kl_weight if rollout else None,
                            advantages=advantage.tolist() if rollout else None,
                            gradients=[row[:n].tolist() for row,n in zip(grad,spec.lengths)],
                            uniform=rollout and bool((advantage == 0).all())))
    return results


if __name__ == '__main__':
    import contextlib
    import json
    import sys
    with contextlib.redirect_stdout(sys.stderr):
        result = simulate(Experiment.model_validate_json(sys.stdin.read()))
    print(json.dumps(result, allow_nan=False))
