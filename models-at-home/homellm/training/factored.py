"""Memory-efficient optimizers shared by text and vision training."""
import math

import torch
from torch import nn


class GaLoreAdamW(torch.optim.Optimizer):
    """Standard one-sided GaLore projection with FP32 AdamW moments.

    Only project trainable linear weights where both moments plus the basis
    are smaller than two dense FP32 moments. All other updates use AdamW.
    """

    def __init__(self, model, *, lr, weight_decay, betas, eps, rank, gap, scale):
        if rank < 1 or gap < 1 or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid GaLore rank, refresh interval or scale")
        if lr < 0 or weight_decay < 0 or eps <= 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("Invalid GaLore AdamW hyperparameters")
        targets = {m.weight for name, m in model.named_modules()
                   if isinstance(m, nn.Linear) and name.split('.')[-1] not in
                   ('lm_head', 'classifier', 'head', 'output')}
        targets.difference_update(m.weight for m in model.modules() if isinstance(m, nn.Embedding))
        projected, dense = [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if p in targets and p.ndim == 2 and rank * (2 * max(p.shape) + min(p.shape)) < 2 * p.numel():
                projected.append(p)
            else:
                dense.append(p)
        if not projected:
            raise ValueError(f"No trainable linear weights benefit from GaLore rank {rank}. Reduce the rank.")
        groups = [dict(params=projected, rank=rank), dict(params=dense, rank=0)]
        super().__init__(groups, dict(lr=lr, weight_decay=weight_decay, betas=betas,
                                     eps=eps, gap=gap, scale=scale))

    def load_state_dict(self, state_dict):
        # Base Optimizer casts floating state to the parameter dtype. Preserve
        # original FP32 values even when resuming with BF16 parameters.
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict['param_groups']):
            for p, key in zip(group['params'], saved['params']):
                for name, value in state_dict['state'].get(key, {}).items():
                    if torch.is_tensor(value):
                        self.state[p][name] = value.to(device=p.device, dtype=torch.float32)

    @staticmethod
    def _basis(grad, rank):
        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
        # Never retain the full SVD storage through a sliced view.
        basis = vh[:rank] if grad.size(0) >= grad.size(1) else u[:, :rank]
        return basis.clone(memory_format=torch.contiguous_format)

    @staticmethod
    def _update(p, state, group):
        g = p.grad.float()
        step = state.get('step', 0)
        if group['rank']:
            right = g.size(0) >= g.size(1)
            if step % group['gap'] == 0:
                state['basis'] = GaLoreAdamW._basis(g, group['rank'])
            basis = state['basis']
            g = g @ basis.T if right else basis.T @ g
        if not step:
            state['m'] = torch.zeros_like(g)
            state['v'] = torch.zeros_like(g)
        step += 1
        state['step'] = step
        b1, b2 = group['betas']
        m = state['m'].lerp_(g, 1 - b1)
        v = state['v'].mul_(b2).addcmul_(g, g, value=1 - b2)
        denom = v.sqrt().div_(math.sqrt(1 - b2 ** step)).add_(group['eps'])
        alpha = -group['lr'] / (1 - b1 ** step)
        p.mul_(1 - group['lr'] * group['weight_decay'])
        if group['rank']:
            delta = m / denom
            update = delta @ basis if right else basis @ delta
            p.add_(update, alpha=alpha * group['scale'])
        else:
            p.addcdiv_(m, denom, value=alpha)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    self._update(p, self.state[p], group)
        return loss


def create_optimizer(model, config, *, lr, weight_decay, betas, eps):
    name = config['optimizer']
    if name == 'galore':
        return GaLoreAdamW(model, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps,
                           rank=config.get('galore_rank', 64), gap=config.get('galore_gap', 200),
                           scale=config.get('galore_scale', 1.0))
    if name == 'adafactor':
        from transformers.optimization import Adafactor
        return Adafactor([p for p in model.parameters() if p.requires_grad], lr=lr,
                         weight_decay=weight_decay, relative_step=False,
                         scale_parameter=False, warmup_init=False)
    raise ValueError(f'Unsupported factored optimizer {name}')
