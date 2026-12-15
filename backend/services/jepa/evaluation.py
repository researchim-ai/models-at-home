"""Frozen-feature evaluation. Fit every transformation on the reference split only."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .catalog import PRETRAINED
from .model import Encoder
from .runtime import decode


def examples(config):
    """Yield (split, class, sample name, frame paths or synthetic seed)."""
    if config['source'] == 'demo':
        # Unseen seeds, labeled by the dominant channel of the moving disk.
        for split, start, count in [('train', 1000, 8), ('test', 2000, 4)]:
            counts = [0, 0, 0]
            for seed in range(start, start + 1000):
                label = int(decode(seed, 1).mean((0, 2, 3)).argmax())
                if counts[label] < count:
                    yield split, ('red', 'green', 'blue')[label], str(seed), seed
                    counts[label] += 1
                if min(counts) == count:
                    break
        return
    root = Path(config['dataset_path'])
    n = config['frames']
    for split in ('train', 'test'):
        folder = root / split
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f'Missing split directory: {folder}')
        for cls in sorted(folder.iterdir()):
            if not cls.is_dir() or cls.is_symlink():
                continue
            for item in sorted(cls.iterdir()):
                if item.is_symlink():
                    continue
                if n == 1 and image_file(item):
                    paths = [item]
                elif n > 1 and item.is_dir():
                    frames = sorted(p for p in item.iterdir() if image_file(p))
                    if len(frames) < n:
                        raise ValueError(f'{item.name} needs at least {n} frames')
                    paths = [frames[i] for i in np.linspace(0, len(frames)-1, n, dtype=int)]
                else:
                    continue
                yield split, cls.name, str(item.relative_to(root)), paths


def image_file(path):
    return not path.is_symlink() and path.is_file() and path.suffix.lower() in ('.png','.jpg','.jpeg','.webp')


def dataset(config, fingerprint=None):
    rows = []
    labels = {'train': set(), 'test': set()}
    seen = set()
    for row in examples(config):
        split, label, name, paths = row
        if len(rows) >= 2000:
            raise ValueError('Use at most 2000 samples per evaluation')
        if fingerprint is not None:
            fingerprint.update(json.dumps([split, label, name]).encode())
        if not isinstance(paths, int):
            digest = hashlib.sha256()
            for p in paths:
                with p.open('rb') as f:
                    digest.update(hashlib.file_digest(f, 'sha256').digest())
            if fingerprint is not None:
                fingerprint.update(digest.digest())
            if split == 'train':
                seen.add(digest.digest())
            elif digest.digest() in seen:
                raise ValueError(f'Duplicate sample in train and test: {name}')
        labels[split].add(label)
        rows.append(row)
    if not 2 <= len(labels['train']) <= 100 or labels['test'] != labels['train']:
        raise ValueError('Expected the same 2–100 nonempty class folders in train and test')
    if sum(r[0] == 'train' for r in rows) < max(3, config['k']):
        raise ValueError('Need at least max(3, k) training samples. Reduce k or add data.')
    return rows, sorted(labels['train'])


def rgb_frames(item, n):
    if isinstance(item, int):
        return [Image.fromarray(((t.permute(1, 2, 0) + 1) * 127.5).byte().numpy()) for t in decode(item, n)]
    frames = []
    for path in item:
        with Image.open(path) as im:
            if im.width * im.height > 24000000:
                raise ValueError(f'Image exceeds 24 MP: {path.name}')
            frames.append(ImageOps.exif_transpose(im).convert('RGB'))
    return frames


def extractor(config):
    device = config['device']
    frames = config['frames']
    spec = PRETRAINED.get(config['encoder'])
    if spec is None:
        from safetensors.torch import load_file
        encoder = Encoder(frames, config['family'])
        encoder.load_state_dict(load_file(Path(config['directory']) / 'encoder.safetensors'))
        encoder.eval().requires_grad_(False).to(device)
        return lambda items: encoder(torch.stack([decode(i, frames) for i in items]).to(device))

    from transformers import AutoImageProcessor, AutoVideoProcessor, AutoModel
    options = dict(revision=spec['revision'], local_files_only=True, trust_remote_code=False)
    processor_type = AutoImageProcessor if frames == 1 else AutoVideoProcessor
    processor = processor_type.from_pretrained(spec['repo'], **options)
    model = AutoModel.from_pretrained(spec['repo'], use_safetensors=True, **options)
    model.eval().requires_grad_(False).to(device)

    def forward(items):
        clips = [rgb_frames(item, frames) for item in items]
        if frames == 1:
            inputs = processor(images=[clip[0] for clip in clips], return_tensors='pt')
            output = model(pixel_values=inputs['pixel_values'].to(device))
        else:
            inputs = processor(videos=clips, do_sample_frames=False, return_tensors='pt')
            output = model(pixel_values_videos=inputs['pixel_values_videos'].to(device), skip_predictor=True)
        return output.last_hidden_state.float().mean(dim=1)

    return forward


def scores(pred, truth, classes):
    confusion = torch.bincount(truth * classes + pred, minlength=classes**2).view(classes, classes)
    recalls = confusion.diag() / confusion.sum(1)
    return dict(accuracy=(pred == truth).float().mean().item(), balanced=recalls.mean().item(),
                confusion=confusion.tolist())


def analyze(x, rows, labels, k, *, export=None):
    if not torch.isfinite(x).all():
        raise ValueError('Non-finite features')
    n = sum(row[0] == 'train' for row in rows)
    y = torch.tensor([labels.index(r[1]) for r in rows])
    classes = len(labels)
    normed = F.normalize(x)
    similarity = normed[n:] @ normed[:n].T
    # Stable ties: earlier train item, then lower class index.
    neighbors = similarity.argsort(dim=1, descending=True, stable=True)[:, :k]
    votes = F.one_hot(y[neighbors], classes).sum(1)
    knn = votes.argmax(1)

    center = x[:n].mean(0)
    centered = x - center
    scale = x[:n].std(0).clamp_min(1e-6)
    scaled = centered / scale
    head = torch.nn.Linear(x.size(1), classes)
    opt = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(scaled[:n]), y[:n])
        loss.backward()
        opt.step()
    with torch.no_grad():
        linear = head(scaled[n:]).argmax(1)
        _, s, vh = torch.linalg.svd(centered[:n], full_matrices=False)
        coords = centered @ vh[:2].T
        variance = s[:2].square() / s.square().sum().clamp_min(1e-12)

    if export is not None:
        # Keep the probe reusable without pickle or a Python model object.
        np.savez(export, features=x.numpy(), labels=[r[1] for r in rows],
                 names=[r[2] for r in rows], split=[r[0] for r in rows],
                 classes=labels, center=center.numpy(), scale=scale.numpy(),
                 weight=head.weight.detach().numpy(), bias=head.bias.detach().numpy(),
                 pca=vh[:2].contiguous().numpy(), k=k)

    points = []
    for i, (split, label, name, _) in enumerate(rows):
        point = dict(index=i, split=split, label=label, name=name, x=coords[i, 0].item(), y=coords[i, 1].item())
        if i >= n:
            j = i - n
            point.update(knn=labels[knn[j]], linear=labels[linear[j]],
                         nearest_index=int(neighbors[j, 0]), nearest=rows[neighbors[j, 0]][2], cosine=similarity[j, neighbors[j, 0]].item())
        points.append(point)
    return dict(dimension=x.size(1), classes=labels, train=n, test=len(rows)-n, points=points,
                variance=variance.tolist(), knn=scores(knn, y[n:], classes),
                linear=scores(linear, y[n:], classes))


def thumbnail(item, frames, path):
    # The thumbnail contains no original file metadata.
    tiles = decode(item, frames)
    chosen = tiles[[0]] if frames == 1 else tiles[[0, frames // 2, frames - 1]]
    pixels = chosen.permute(2, 0, 3, 1).reshape(64, -1, 3)
    Image.fromarray(((pixels + 1) * 127.5).byte().numpy()).save(path, quality=85)


def evaluate(config, output, report):
    started = time.monotonic()
    torch.manual_seed(42)
    # Protocol version covers the synthetic generator, transforms, probe and scoring rules.
    fingerprint = hashlib.sha256(json.dumps(['probe-v1',config['source'],config['frames'],config['k']]).encode())
    rows, labels = dataset(config, fingerprint)
    total = len(rows)
    report(dict(status='loading', total=total))
    encode = extractor(config)
    features = []
    batch = config['batch_size']
    with torch.no_grad():
        for i in range(0, total, batch):
            features.append(encode([row[3] for row in rows[i:i+batch]]).float().cpu())
            if config.get('previews'):
                for offset, row in enumerate(rows[i:i+batch]):
                    thumbnail(row[3], config['frames'], output / f'preview-{i+offset}.jpg')
            report(dict(status='encoding', done=min(i+batch, total), total=total))
    report(dict(status='probing', done=total, total=total))
    x = torch.cat(features)
    result = analyze(x, rows, labels, config['k'], export=output / 'features.npz')
    result['protocol'] = fingerprint.hexdigest()
    result['seconds'] = time.monotonic() - started
    result['peak_mib'] = torch.cuda.max_memory_allocated() / 2**20 if config['device'] == 'cuda' else None
    result['settings'] = {k: v for k, v in config.items() if k not in ('directory', 'dataset_path')}
    (output / 'report.json').write_text(json.dumps(result, allow_nan=False), encoding='utf8')
    report(dict(status='completed', done=total, total=total, protocol=result['protocol'],
                linear=result['linear']['accuracy'], knn=result['knn']['accuracy']))
