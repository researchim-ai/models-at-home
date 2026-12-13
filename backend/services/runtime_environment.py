"""One Studio interpreter for every built-in worker.

MAH_PYTHON selects the backend itself. Per-service overrides remain explicit
advanced options; no feature discovers or creates a second .venv automatically.
"""
import os
from pathlib import Path
import sys


def python_command(override=None):
    value=os.environ.get(override) if override else None
    if not value:return sys.executable
    path=Path(value).expanduser().absolute()
    if not path.is_file() or not os.access(path,os.X_OK):
        raise ValueError(f'{override} is not an executable Python: {path}')
    return str(path)


def pip_install_command(packages):
    constraints=Path(__file__).resolve().parents[1]/'constraints/unified-core.txt'
    return [sys.executable,'-m','pip','install','--disable-pip-version-check','--constraint',str(constraints),*map(str,packages)]


def package_install_lock():
    from filelock import FileLock
    return FileLock(str(Path(sys.prefix)/'.studio-package-install.lock'), timeout=1800)
