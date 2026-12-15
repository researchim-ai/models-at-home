"""Portable references to completed local image encoder runs. No torch at API startup."""
from hashlib import sha256
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field

from backend.paths import get_project_root
from backend.services.jepa.catalog import METHODS


class VisionComponent(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(pattern=r'^[0-9a-f]{32}$')
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    method: str = Field(max_length=32)
    frozen: bool = True


def workspace():
    return get_project_root(Path(__file__).resolve().parents[2] / 'models-at-home')


def artifact(root, key):
    directory = Path(root) / '.jepa' / key
    if not re.fullmatch('[a-f0-9]{32}', key) or directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError('Invalid JEPA run')

    def read(name, limit):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            raise ValueError('Missing or invalid JEPA artifact: ' + name)
        return path.read_bytes()

    progress = json.loads(read('metrics.json', 16 << 20))
    if not isinstance(progress, dict) or progress.get('status') != 'completed':
        raise ValueError('JEPA training is incomplete')
    meta = json.loads(read('encoder.json', 4096))
    method = meta.get('method') if isinstance(meta, dict) else None
    recipe = METHODS.get(method) if isinstance(method, str) else None
    if not recipe or recipe['frames'] != 1 or meta != dict(method=method, family=recipe['family'],
            frames=1, size=64, dim=64, normalization='RGB / 127.5 - 1'):
        raise ValueError('Expected a compatible single-frame JEPA encoder')
    weights = read('encoder.safetensors', 1 << 20)
    from safetensors import SafetensorError, deserialize
    try:
        tensors = dict(deserialize(weights))
    except SafetensorError as exc:
        raise ValueError('Invalid JEPA safetensors') from exc
    if (tensors.get('position', {}).get('shape') != [1, 64, 64]
            or tensors.get('patch.weight', {}).get('shape') != [64, 3, 8, 8]
            or any(t['dtype'] != 'F32' for t in tensors.values())):
        raise ValueError('Unsupported JEPA encoder layout')
    return VisionComponent(id=key, method=method, sha256=sha256(weights).hexdigest()), meta, weights


def available(root):
    base = Path(root) / '.jepa'
    if not base.is_dir() or base.is_symlink():
        return []
    items = []
    for path in base.iterdir():
        try:
            ref, _, _ = artifact(root, path.name)
            items.append((path.stat().st_mtime, ref.model_dump()))
        except (ValueError, OSError):
            continue
    return [item for _, item in sorted(items, key=lambda pair: pair[0], reverse=True)]


def verified(config, root=None):
    ref = VisionComponent.model_validate(config['vision_component'])
    try:
        actual, meta, weights = artifact(root or workspace(), ref.id)
    except OSError as exc:
        raise ValueError('Cannot read JEPA encoder') from exc
    if actual.method != ref.method or actual.sha256 != ref.sha256:
        raise ValueError('JEPA encoder changed. Select the encoder again.')
    return meta, weights


def validate_component(config, root=None):
    if not config.get('vision_component'):
        return
    if config.get('architecture') not in ('native_vla', 'blueprint_vla', 'blueprint_vlm', 'rssm', 'latent_gru'):
        raise ValueError('JEPA requires a native world model, native VLA or multimodal blueprint')
    ref = config['vision_component']
    if (METHODS.get(ref['method']) or {}).get('frames') != 1:
        raise ValueError('Expected a compatible single-frame JEPA encoder')
    if not config.get('resume_from_checkpoint'):
        verified(config, root)


def initialize(model, config):
    """Only for new training and probes. Restoring a model uses its complete state dict."""
    if config.get('vision_component') and not config.get('resume_from_checkpoint'):
        from safetensors.torch import load
        from backend.services.vision_adapter import VisionAdapter
        _, weights = verified(config)
        adapter, = (m for m in model.modules() if isinstance(m, VisionAdapter))
        adapter.encoder.load_state_dict(load(weights), strict=True)
