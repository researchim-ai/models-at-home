"""Standalone data and training loop, also embedded in the exported notebook."""
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import save_file
import torch


def samples(c):
    if c['source'] == 'demo':
        return list(range(128))
    root = Path(c['dataset_path']).expanduser()
    if not root.is_dir():
        raise ValueError(f'Expected a directory: {root}')
    folders = {}
    for path in root.rglob('*'):
        if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp') and path.is_file() and not path.is_symlink():
            folders.setdefault(path.parent, []).append(path)
    n = c['frames']
    items = []
    for folder in sorted(folders):
        paths = sorted(folders[folder])
        items.extend(paths[i:i+n] for i in range(0, len(paths)-n+1, n))
    if len(items) < c['batch_size']:
        raise ValueError(f"Found {len(items)} samples of {n} frame(s). Need at least {c['batch_size']} for one batch.")
    return items


def decode(item, frames):
    if isinstance(item, int):
        # Moving coloured disks with a reproducible background.
        rng = np.random.default_rng(item)
        y, x = np.mgrid[:64, :64]
        cx, cy = rng.integers(16, 48, 2)
        dx, dy = rng.integers(1, 5, 2)
        color = rng.uniform(.3, 1, 3)
        mask = np.stack([(x-cx-i*dx)**2 + (y-cy-i*dy)**2 < 100 for i in range(frames)])
        images = mask[..., None] * color + rng.uniform(0, .1, (1, 64, 64, 3))
    else:
        images = []
        for path in item:
            with Image.open(path) as image:
                if image.width * image.height > 24000000:
                    raise ValueError(f'Image exceeds 24 MP: {path.name}')
                images.append(np.asarray(ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'), (64, 64))))
        images = np.stack(images).astype(np.float32) / 255.
    return torch.as_tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) * 2 - 1


def preview(x):
    import base64
    from io import BytesIO

    tiles = x[:4].detach().cpu().permute(0, 3, 1, 4, 2).reshape(-1, 64 * x.size(1), 3)
    pixels = ((tiles + 1) * 127.5).clamp(0, 255).byte().numpy()
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def train(c, build, output=None, report=None, probe=False):
    torch.manual_seed(c['seed'])
    rng = random.Random(c['seed'])
    items = samples(c)
    device = torch.device(c['device'])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = build(c).to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=c['lr'])
    history = []
    started = time.monotonic()
    order = []
    for step in range(1, (1 if probe else c['steps']) + 1):
        if len(order) < c['batch_size']:
            order = list(items)
            rng.shuffle(order)
        x = torch.stack([decode(order.pop(), c['frames']) for _ in range(c['batch_size'])]).to(device)
        opt.zero_grad(set_to_none=True)
        loss, main, aux, features = model(x, c)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if hasattr(model, 'teacher'):
            model.update_teacher(c['ema'])
        if step == 1 or step % max(1, c['steps'] // 200) == 0 or step == c['steps']:
            spread = features.detach().std(0, unbiased=False).mean().item()
            history.append(dict(step=step, loss=loss.item(), main=main.item(), aux=aux.item(), spread=spread))
            stats = dict(step=step, history=history, seconds=time.monotonic()-started,
                         peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == 'cuda' else None)
            if report:
                report(dict(status='running', **stats))
        del loss, main, aux, features
    if probe:
        return dict(preview=preview(x), samples=len(items), parameters=sum(p.numel() for p in model.encoder.parameters()),
                    device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                    peak_mib=stats['peak_mib'], seconds=stats['seconds'], loss=history[0]['loss'])
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    save_file(model.encoder.state_dict(), output / 'encoder.safetensors')
    (output / 'encoder.json').write_text(json.dumps(dict(frames=c['frames'], family=c['family'],
        method=c['method'], size=64, dim=64, normalization='RGB / 127.5 - 1')), encoding='utf8')
    if report:
        report(dict(status='completed', **stats))
    return model.encoder.eval(), history
