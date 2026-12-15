"""Opt-in local diagnostics. No paths, prompts, host names or secrets in the report."""
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import threading
import time

PACKAGES = ('torch', 'torchvision', 'numpy', 'scikit-learn', 'transformers', 'accelerate',
            'peft', 'datasets', 'unsloth', 'liger-kernel', 'bitsandbytes', 'diffusers', 'lerobot')
FOLDERS = {
    'models': ('models', '.cache/huggingface'), 'datasets': ('datasets',), 'outputs': ('out',),
    'experiments': ('.runs', '.jepa', '.jepa-evals', '.selection', '.lab'),
    'environments': ('environment-assets', 'environment-runtimes'), 'trash': ('.trash',),
}
_lock = threading.Lock()


def storage(root: Path, limit=100000):
    disk = shutil.disk_usage(root)
    groups = {}
    seen = set()
    partial = False
    deadline = time.monotonic() + 4
    for name, folders in FOLDERS.items():
        total = count = 0
        stack = [root / f for f in folders if not any(
            parent.is_symlink() or getattr(parent, 'is_junction', lambda: False)()
            for parent in (root / f).parents if parent != root and root in parent.parents)]
        while stack:
            if limit <= 0 or time.monotonic() > deadline:
                partial = True
                break
            path = stack.pop()
            limit -= 1
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(path, 'is_junction', lambda: False)():
                    continue
                if stat.S_ISDIR(info.st_mode):
                    with os.scandir(path) as entries:
                        for item in entries:
                            if len(stack) >= limit or time.monotonic() > deadline:
                                partial = True
                                break
                            stack.append(Path(item.path))
                elif stat.S_ISREG(info.st_mode):
                    identity = (info.st_dev, info.st_ino)
                    if info.st_ino and identity in seen:
                        continue
                    seen.add(identity)
                    total += info.st_size
                    count += 1
            except FileNotFoundError:
                continue
            except OSError:
                partial = True
        groups[name] = dict(bytes=total, files=count)
    return dict(total=disk.total, free=disk.free, groups=groups, partial=partial)


PROBE = """
import json
import torch
import sklearn, numpy, torchvision, transformers, peft, datasets
torch.set_num_threads(2)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = torch.nn.Linear(8, 2).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=.01)
before = model.weight.detach().clone()
loss = model(torch.ones(4,8,device=device)).square().mean()
loss.backward()
opt.step()
if not torch.isfinite(loss) or not torch.isfinite(model.weight).all() or torch.equal(before, model.weight):
    raise RuntimeError('No finite update')
print(json.dumps(dict(ok=True, device=device, cuda=torch.version.cuda, loss=loss.item())))
"""


def diagnose(root):
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    if not _lock.acquire(blocking=False):
        raise BlockingIOError('Diagnostics already running')
    try:
        try:
            test = subprocess.run([sys.executable, '-I', '-c', PROBE], capture_output=True,
                                  text=True, errors='replace', timeout=60)
            if test.returncode:
                error = 'numpy_abi' if 'numpy.dtype size changed' in test.stderr else 'runtime'
                probe = dict(ok=False, error=error)
            else:
                probe = json.loads(test.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            probe = dict(ok=False, error='timeout')
        except (IndexError, ValueError, OSError):
            probe = dict(ok=False, error='runtime')
        return dict(python=platform.python_version(), system=platform.system(), packages=packages,
                    probe=probe, storage=storage(root))
    finally:
        _lock.release()
