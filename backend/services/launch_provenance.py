"""Record launch-time code fingerprints without importing ML packages or changing configs."""
import hashlib
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
import platform
import time
from backend.paths import bundled_runtime_root


def capture(cmd):
    root=Path(__file__).resolve().parents[2];runtime=bundled_runtime_root();digest=hashlib.sha256();count=0
    folders=[root/'backend/services']+([runtime/'homellm'] if runtime else [])
    for folder in folders:
        for file in sorted(folder.rglob('*.py')):
            if any(part in ('__pycache__','vendor','.venv') for part in file.parts) or file.is_symlink():continue
            if file.stat().st_size>4*2**20:continue
            digest.update(str(file.relative_to(folder)).encode());digest.update(file.read_bytes());count+=1
    versions={}
    for name in ('torch','transformers','peft','unsloth','datasets'):
        try:versions[name]=version(name)
        except PackageNotFoundError:versions[name]=None
    return {'recorded_at':time.time(),'supervisor_python':platform.python_version(),'worker_python_executable':cmd[0],'source_sha256':digest.hexdigest(),'source_files':count,
            'supervisor_package_versions':versions,'entrypoint':next((str(Path(arg)) for arg in cmd[1:] if arg.endswith('.py')),None),'module':cmd[cmd.index('-m')+1] if '-m' in cmd and cmd.index('-m')+1<len(cmd) else None,
            'note':'Launch-time fingerprint of backend/services and bundled homellm Python sources; vendor code, weights and external services are outside this fingerprint. Source files are not copied.'}
