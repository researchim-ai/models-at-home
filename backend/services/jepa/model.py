"""Compact JEPA objectives. Input layout is batch, frames, RGB, height, width."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def block():
    return nn.TransformerEncoderLayer(64, 4, 192, batch_first=True, norm_first=True,
                                      activation='gelu', dropout=0.)


def tube_indices(frames, blocks, device):
    # Disjoint 2x2 targets on an 8x8 grid, shared across the temporal window.
    grid = torch.arange(64 * frames, device=device).view(frames, 4, 2, 4, 2)
    order = torch.randperm(16, device=device)
    groups = grid.permute(1, 3, 0, 2, 4).reshape(16, -1)[order]
    return groups[blocks:].flatten(), groups[:blocks].flatten()


class Encoder(nn.Module):
    def __init__(self, frames, family):
        super().__init__()
        self.causal = family == 'causal'
        self.patch = nn.Conv2d(3, 64, 8, stride=8)
        self.position = nn.Parameter(torch.randn(1, frames * 64, 64) * .02)
        self.layers = nn.ModuleList([block(), block()])
        if self.causal:
            self.cls = nn.Parameter(torch.randn(1, 1, 64) * .02)
        self.norm = nn.LayerNorm(64)

    def forward(self, x, keep=None, *, levels=False, drop=False):
        batch, frames = x.shape[:2]
        tokens = self.patch(x.flatten(0, 1)).flatten(2).transpose(1, 2)
        tokens = tokens.reshape(batch, -1, 64) + self.position
        mask = None
        if keep is not None:
            tokens = tokens[:, keep]
        if self.causal:
            times = torch.arange(frames, device=x.device).repeat_interleave(64)
            if drop:
                ids = torch.randperm(len(times), device=x.device)[:len(times) // 4]
                times, tokens = times[ids], tokens[:, ids]
            tokens = torch.cat((tokens, self.cls.expand(batch, -1, -1)), dim=1)
            times = torch.cat((times, times.new_tensor([frames])))
            mask = times[None, :] > times[:, None]
        outputs = []
        for layer in self.layers:
            tokens = layer(tokens, src_mask=mask)
            if levels:
                outputs.append(self.norm(tokens))
        if levels:
            return outputs
        return self.norm(tokens[:, -1] if self.causal else tokens.mean(1))


class Masked(nn.Module):
    def __init__(self, encoder, dense):
        super().__init__()
        self.encoder = encoder
        self.teacher = deepcopy(encoder).requires_grad_(False)
        self.dense = dense
        self.mask = nn.Parameter(torch.randn(1, 1, 64) * .02)
        self.predictors = nn.ModuleList([nn.Sequential(block(), nn.Linear(64, 64))
                                         for _ in range(2 if dense else 1)])

    @torch.no_grad()
    def update_teacher(self, momentum):
        for target, online in zip(self.teacher.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1 - momentum)

    def forward(self, x, c):
        visible, hidden = tube_indices(x.size(1), c['blocks'], x.device)
        student = self.encoder(x, visible, levels=True)
        with torch.no_grad():
            targets = self.teacher(x, levels=True)
        queries = (self.mask + self.encoder.position[:, hidden]).expand(len(x), -1, -1)
        losses, context = [], []
        for i, predictor in enumerate(self.predictors, 1):
            pred = predictor(torch.cat([student[-i], queries], dim=1))
            pred_v, pred_h = pred.split([len(visible), len(hidden)], dim=1)
            losses.append(F.l1_loss(pred_h, targets[-i][:, hidden]))
            if self.dense:
                context.append(F.l1_loss(pred_v, targets[-i][:, visible]))
        main = torch.stack(losses).mean()
        aux = torch.stack(context).mean() if context else main.new_zeros(())
        return main + c['alpha'] * aux, main, aux, student[-1].mean(1)


def sigreg(z):
    # [views, batch, dim]. Integrate characteristic function error on [0, 3].
    a = F.normalize(torch.randn(z.size(-1), 128, device=z.device), dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    phase = (z @ a).unsqueeze(-1) * t
    gaussian = (-.5 * t.square()).exp()
    error = (phase.cos().mean(1) - gaussian).square() + phase.sin().mean(1).square()
    return z.size(1) * torch.trapezoid(error * gaussian, t).mean()


class PolarRegNaive(nn.Module):
    def __init__(self, batch, dim):
        super().__init__()
        from scipy.stats import beta, chi
        import numpy as np

        def q(n):
            return (np.arange(n) + .5) / n

        pairs = torch.triu_indices(batch, batch, 1)
        shape = (dim - 1) / 2
        self.register_buffer('pairs', pairs)
        self.register_buffer('radii', torch.Tensor(chi.ppf(q(batch * 3), dim)))
        self.register_buffer('angles', torch.Tensor(2 * beta.ppf(q(pairs.size(1)), shape, shape) - 1))

    def forward(self, z):
        direction = F.normalize(z.mean(0), dim=-1)
        dots = (direction @ direction.T)[self.pairs[0], self.pairs[1]]
        return (F.mse_loss(z.norm(dim=-1).flatten().sort().values, self.radii)
                + F.mse_loss(dots.sort().values, self.angles))


def views(x):
    # One spatial transform per clip. Keep the temporal window aligned.
    batch, frames = x.shape[:2]
    result = [x]
    for _ in range(2):
        theta = x.new_zeros(batch, 2, 3)
        scale = torch.rand(batch, 1, device=x.device) * .35 + .5
        theta[:, 0, 0] = theta[:, 1, 1] = scale[:, 0]
        theta[:, :, 2] = (torch.rand(batch, 2, device=x.device) * 2 - 1) * (1 - scale)
        image = x.flatten(1, 2)
        grid = F.affine_grid(theta, image.shape, align_corners=False)
        crop = F.grid_sample(image, grid, align_corners=False).view_as(x)
        gain = torch.rand(batch, 1, 3, 1, 1, device=x.device) * .4 + .8
        result.append((crop * gain).clamp(-1, 1))
    return torch.stack(result)


class MultiView(nn.Module):
    def __init__(self, encoder, family, batch):
        super().__init__()
        self.encoder = encoder
        self.project = nn.Sequential(nn.Linear(64, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Linear(128, 32))
        self.regularizer = PolarRegNaive(batch, 32) if family == 'polar' else sigreg
        self.family = family

    def forward(self, x, c):
        features = self.encoder(views(x).flatten(0, 1), drop=self.encoder.causal)
        z = self.project(features).reshape(3, len(x), -1)
        target = z[:1] if self.encoder.causal else z.mean(0, keepdim=True)
        main = (z - target).square().mean()
        aux = self.regularizer(z)
        weight = c['regularization']
        return ((1 - weight if self.family == 'sigreg' else 1) * main + weight * aux,
                main, aux, features[:len(x)])


def build(c):
    encoder = Encoder(c['frames'], c['family'])
    if c['family'] in ('masked', 'dense'):
        return Masked(encoder, c['family'] == 'dense')
    return MultiView(encoder, c['family'], c['batch_size'])
