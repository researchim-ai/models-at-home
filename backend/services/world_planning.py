"""Batched random shooting over an explicit action palette. No environment interaction."""
import torch


@torch.no_grad()
def plan(model, frame, state, palette, supervised, *, candidates, discount, seed):
    if not supervised.get('rewards'):
        raise ValueError('Planning requires a model trained on episodes with rewards')
    horizon = len(palette)
    if horizon < 2 or palette.unique(dim=0).size(0) < 2:
        raise ValueError('Planning requires at least two distinct actions')
    # Generate on CPU for the same candidate set across CPU and CUDA. Row 0 is the baseline.
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(horizon, (candidates, horizon), generator=generator)
    ids[0] = torch.arange(horizon)
    choices = ids.to(palette.device)
    h, z = (x.expand(candidates, -1) for x in model.observe(frame, state))
    returns = palette.new_zeros(candidates)
    survival = palette.new_ones(candidates)
    for indices in choices.unbind(1):
        h, z = model.transition(h, z, palette.index_select(0, indices))
        features = torch.cat([h, z], -1)
        returns.addcmul_(survival, model.reward_head(features).squeeze(-1))
        survival.mul_(discount)
        if supervised.get('dones'):
            survival.mul_((-model.done_head(features).squeeze(-1)).sigmoid())
    if not torch.isfinite(returns).all():
        raise ValueError('Non-finite predicted returns')
    best = int(returns.argmax())
    return dict(indices=ids[best].tolist(), baseline=float(returns[0]), score=float(returns[best]),
                candidates=candidates, discount=discount, seed=seed, uses_done=bool(supervised.get('dones')))
