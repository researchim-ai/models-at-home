"""Count checkpoint elements without loading tensors into RAM or VRAM."""
from pathlib import Path
import math
import json


def elements(folder):
    from safetensors import safe_open
    root = Path(folder)
    index = root/'model.safetensors.index.json'
    if (root/'model.safetensors').is_file():
        files = [root/'model.safetensors']
    elif index.is_file():
        names = set(json.loads(index.read_text())['weight_map'].values())
        if any(Path(name).name != name or not name.endswith('.safetensors') for name in names):
            raise ValueError('Invalid checkpoint shard name')
        files = [root/name for name in names]
    else:
        raise ValueError('Expected model.safetensors or a sharded safetensors index')
    count = 0
    for path in files:
        if not path.is_file():
            raise ValueError(f'Missing shard {path.name}')
        with safe_open(path, framework='pt', device='cpu') as tensors:
            count += sum(math.prod(tensors.get_slice(k).get_shape()) for k in tensors.keys())
    return count
