"""Portable data is opt-in. Never walk arbitrary model directories or copy scripts."""

import base64
import hashlib
import json
import re
from pathlib import Path, PureWindowsPath

from .bundle import ROOT

LIMIT = 16 * 1024**2
DATA_FIELDS = ('dataset_path', 'dataset', 'val_data_path', 'validation_path')
IMAGE_FIELDS = {'image', 'next_image', 'images', 'frames', 'input_image_path', 'image_path', 'image_url'}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def references(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in IMAGE_FIELDS and value:
                for ref in value if isinstance(value, list) else [value]:
                    if isinstance(ref, dict):
                        ref = ref.get('url')
                    if not isinstance(ref, str):
                        raise ValueError('Expected local image filenames in the dataset')  # noqa: TRY004 - export validation
                    if not ref.startswith('data:image/'):
                        yield ref
            elif key in ('messages', 'content', 'conversations'):
                yield from references(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from references(value)


def capture(params, include, kind):
    from backend.routes.training import PROJECT_ROOT

    roots = (PROJECT_ROOT.resolve() / 'datasets', ROOT.resolve() / 'examples')
    payload = {}
    manifest = {}
    size = 0

    def add(source, target, allowed):
        nonlocal size
        if target in payload:
            return
        if source.suffix.lower() not in allowed or not any(
            source.resolve().is_relative_to(root) for root in roots
        ):
            raise ValueError(
                'Only Studio datasets/ and bundled examples/ can be embedded. Use paths for other data.'
            )
        if not source.is_file() or source.is_symlink() or source.resolve() != source.absolute():
            raise ValueError('Missing file or symlink in embedded data')
        if len(payload) >= 2048 or source.stat().st_size > LIMIT - size:
            raise ValueError('Embedded data exceeds 16 MiB or 2048 files. Export using local paths.')
        with source.open('rb') as stream:
            data = stream.read(LIMIT - size + 1)
        size += len(data)
        if size > LIMIT:
            raise ValueError('Embedded data exceeds 16 MiB')
        payload[target] = base64.b64encode(data).decode('ascii')
        return data

    for key in DATA_FIELDS:
        if not params.get(key):
            continue
        path = Path(params[key]).expanduser()
        if not include:
            if (
                path.suffix.lower() in ('.jsonl', '.txt', '.csv', '.parquet')
                and path.is_file()
                and path.stat().st_size <= 64 * 1024**2
            ):
                with path.open('rb') as stream:
                    manifest[key] = {'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
            continue
        target = f'inputs/{key}/data{path.suffix.lower()}'
        data = add(path, target, {'.jsonl', '.txt', '.csv'})
        manifest[key] = {'sha256': hashlib.sha256(data).hexdigest(), 'file': target}
        params[key] = target
        if kind in ('vlm', 'vla', 'world', 'diffusion') and path.suffix.lower() == '.jsonl':
            base = Path(params.get('data_base_dir') or path.parent) if kind == 'vlm' else path.parent
            for line in data.decode('utf-8-sig').splitlines():
                if not line.strip():
                    continue
                for ref in references(json.loads(line)):
                    rel = Path(ref)
                    if (
                        rel.is_absolute()
                        or PureWindowsPath(ref).anchor
                        or '..' in rel.parts
                        or '\\' in ref
                        or ':' in ref
                        or ref.startswith('~')
                    ):
                        raise ValueError(
                            'Use relative image paths inside the dataset directory for embedding'
                        )
                    # VLM uses a shared image base. World/VLA resolve relative to the split.
                    parent = 'inputs/dataset_path' if kind == 'vlm' else f'inputs/{key}'
                    add(base / rel, parent + '/' + rel.as_posix(), IMAGE_TYPES)
    if include and not manifest:
        raise ValueError('No file dataset to embed')
    if include and params.get('data_base_dir'):
        params['data_base_dir'] = 'inputs/dataset_path'
        manifest['data_base_dir'] = {'file': 'inputs/dataset_path'}
    return payload, manifest, size


def snapshots(params):
    # Only immutable HF cache paths have enough information for a safe automatic
    # mapping. Local checkpoints and edited output directories remain explicit.
    result = {}
    for key in ('model_path', 'model_id', 'tokenizer_path', 'teacher', 'student', 'model'):
        raw = params.get(key)
        if not raw or not isinstance(raw, str):
            continue
        path = Path(raw)
        if path.parent.name != 'snapshots' or not re.fullmatch('[a-f0-9]{40}', path.name):
            continue
        cached = path.parent.parent.name
        if not cached.startswith('models--') or not path.is_dir():
            continue
        repo = cached.removeprefix('models--').replace('--', '/')
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)?', repo):
            continue
        files = {}
        for file in sorted(path.iterdir()):
            if file.suffix not in {
                '.safetensors',
                '.json',
                '.txt',
                '.model',
                '.jinja',
                '.tiktoken',
                '.py',
                '.bin',
            }:
                continue
            if not file.is_file() or not re.fullmatch('[a-zA-Z0-9_.-]+', file.name):
                continue
            # The repository link names the LFS SHA. A second link may lead to
            # a shared cache whose object IDs use a different digest.
            link = file.readlink() if file.is_symlink() else None
            digest = None
            if link and link.parent in (Path('../../blobs'), path.parent.parent / 'blobs') and re.fullmatch('[a-f0-9]{64}', link.name):
                digest = link.name
            if not digest:
                with file.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            files[file.name] = {'bytes': file.stat().st_size, 'sha256': digest}
        if files:
            result[key] = {'repo': repo, 'revision': path.name, 'files': files}
    return result
