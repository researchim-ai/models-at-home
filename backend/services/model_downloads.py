"""Bounded, deduplicated HF downloads, independent of GPU/training environments."""
from __future__ import annotations
import fnmatch
import hashlib
import json
import queue
import threading
from pathlib import Path, PurePosixPath
from backend.paths import atomic_json

_lock = threading.RLock()
_jobs: dict[tuple[str, str], dict] = {}
_pending: queue.Queue = queue.Queue(maxsize=16)
_started = False


def plan(repo_id='', revision='', world_model_id='', game='Breakout', diffusion_model_id=''):
    if diffusion_model_id:
        if world_model_id:raise ValueError('Choose one model family per download')
        from backend.services.diffusion.catalog import download_spec
        return download_spec(diffusion_model_id)
    patterns = None
    if world_model_id:
        from backend.services.world_catalog import model_info
        try:
            info = model_info(world_model_id)
        except StopIteration:
            raise ValueError('Unknown world model')
        repo_id, revision = info['repo_id'], revision or info['revision']
        if info['provider'] == 'diamond':
            patterns = [f'atari_100k/models/{game}.pt']
        else:
            patterns = ['model_index.json', 'transformer/*', 'vae/*', 'scheduler/*', 'text_tokenizer/*', 'sound_tokenizer/*']
    from backend.services.jepa.catalog import PRETRAINED
    if any(repo_id == m['repo'] and revision == m['revision'] for m in PRETRAINED.values()):
        patterns = ['config.json', 'model.safetensors', '*preprocessor_config.json']
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(repo_id)
    return dict(repo_id=repo_id, revision=revision or 'main', patterns=patterns)


def _public(job):
    return {k: v for k, v in job.items() if not k.startswith('_')}


def _valid_receipt(saved):
    root = Path(saved.get('path', ''))
    files = saved.get('_files') or []
    return bool(files) and root.is_dir() and all(
        (root / f['name']).is_file() and (root / f['name']).stat().st_size == f['size'] for f in files)


def ensure(root: Path, spec: dict, start=True):
    global _started
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
    folder = root / '.downloads'
    receipt = folder / f'{key}.json'
    identity = (str(root.resolve()), key)
    with _lock:
        job = _jobs.get(identity)
        if job and job['status'] in ('queued', 'downloading'):
            return _public(job)
        if receipt.is_file():
            try:
                saved = json.loads(receipt.read_text())
                if _valid_receipt(saved):
                    _jobs[identity] = saved
                    return _public(saved)
            except (ValueError, OSError, KeyError):
                pass
        if not start:
            return _public(job) if job and job['status'] in ('error', 'cancelled') else dict(id=key, status='missing', **spec)
        if _pending.full():
            raise ValueError('Download queue is full. Wait for an active download to finish.')
        job = dict(id=key, **spec, status='queued', completed_files=0, total_files=0,
                   completed_bytes=0, total_bytes=0, current_file='', error='', path='', _cancel=False)
        _jobs[identity] = job
        if not _started:
            for index in range(2):
                threading.Thread(target=_worker, name=f'model-download-{index}', daemon=True).start()
            _started = True
        _pending.put_nowait((job, receipt))
        return _public(job)


def get(root, job_id):
    with _lock:
        job = _jobs.get((str(root.resolve()), job_id))
        if job:
            return _public(job)
    file = root / '.downloads' / f'{job_id}.json'
    if file.is_file():
        saved = json.loads(file.read_text())
        if _valid_receipt(saved):
            return _public(saved)
    raise KeyError(job_id)


def cancel(root, job_id):
    with _lock:
        job = _jobs.get((str(root.resolve()), job_id))
        if not job:
            raise KeyError(job_id)
        if job['status'] in ('queued', 'downloading'):
            job['_cancel'] = True
            if job['status'] == 'queued':
                job['status'] = 'cancelled'
        return _public(job)


def _update(job, **values):
    with _lock:
        job.update(values)


def _worker():
    while True:
        job, receipt = _pending.get()
        try:
            _download(job, receipt)
        except Exception as error:
            # Do not echo HTTP headers, signed URLs or local credentials to the UI.
            code = getattr(getattr(error, 'response', None), 'status_code', None)
            message = {
                401: 'Hugging Face authentication required. Configure HF_TOKEN for the backend and retry.',
                403: 'Access denied. Accept the model license on Hugging Face and configure HF_TOKEN, then retry.',
                404: 'Model or revision not found, or this account has no access.',
            }.get(code, 'Not enough free disk space in the Hugging Face cache.' if isinstance(error, OSError) and str(error) == 'Insufficient cache disk space' else f'Download failed ({type(error).__name__}). Check network, free disk space and model access, then retry.')
            _update(job, status='error', error=message)
        finally:
            _pending.task_done()


def _download(job, receipt):
    from huggingface_hub import HfApi, hf_hub_download
    if job['_cancel']:
        _update(job, status='cancelled')
        return
    _update(job, status='downloading')
    info = HfApi().model_info(job['repo_id'], revision=job['revision'], files_metadata=True)
    files = [f for f in info.siblings if not job['patterns'] or any(fnmatch.fnmatchcase(f.rfilename, p) for p in job['patterns'])]
    if not files:
        raise ValueError('No matching files')
    for file in files:
        parts = PurePosixPath(file.rfilename).parts
        if not parts or '..' in parts or PurePosixPath(file.rfilename).is_absolute() or '\\' in file.rfilename:
            raise ValueError('Invalid filename in repository')
    _update(job, resolved_revision=info.sha, total_files=len(files), total_bytes=sum(f.size or 0 for f in files))
    import shutil
    from huggingface_hub import constants, try_to_load_from_cache
    cache = Path(constants.HF_HUB_CACHE)
    while not cache.exists():
        cache = cache.parent
    required = 0
    for file in files:
        cached_file = try_to_load_from_cache(job['repo_id'], file.rfilename, revision=info.sha)
        if not isinstance(cached_file, str) or not Path(cached_file).is_file():
            required += file.size or 0
    if required > shutil.disk_usage(cache).free:
        raise OSError('Insufficient cache disk space')
    manifest = []
    snapshot = None
    for file in files:
        if job['_cancel']:
            _update(job, status='cancelled')
            return
        _update(job, current_file=file.rfilename)
        downloaded = Path(hf_hub_download(job['repo_id'], filename=file.rfilename, revision=info.sha))
        size = downloaded.stat().st_size
        if file.size is not None and size != file.size:
            raise ValueError('Downloaded file size mismatch')
        root = downloaded
        for _ in PurePosixPath(file.rfilename).parts:
            root = root.parent
        if snapshot is not None and root != snapshot:
            raise ValueError('Inconsistent snapshot path')
        snapshot = root
        manifest.append(dict(name=file.rfilename, size=size))
        _update(job, completed_files=len(manifest), completed_bytes=sum(f['size'] for f in manifest))
    if job['_cancel']:
        _update(job, status='cancelled')
        return
    with _lock:
        completed = dict(job, status='ready', path=str(snapshot), current_file='', _files=manifest)
        atomic_json(receipt, completed)
        job.update(completed)


def cached(root):
    result = []
    for file in sorted((root / '.downloads').glob('*.json')):
        try:
            saved = json.loads(file.read_text())
            if saved.get('status') == 'ready' and _valid_receipt(saved):
                result.append(saved)
        except (ValueError, OSError, KeyError):
            continue
    return result
