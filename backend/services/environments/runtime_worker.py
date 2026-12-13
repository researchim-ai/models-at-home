"""Install a fixed official dependency into the shared Studio environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--metrics',required=True);args=p.parse_args();root=Path(args.root)
try:
    root.mkdir(parents=True,exist_ok=True);(root/'ready.json').unlink(missing_ok=True)
    from backend.services.runtime_environment import pip_install_command, package_install_lock
    python=Path(sys.executable)
    atomic_json(Path(args.metrics),{'status':'installing_dependencies','stage':'openenv_setup'})
    with package_install_lock():
        subprocess.run(pip_install_command(['openenv==0.15.0']),check=True,timeout=1800)
        subprocess.run([sys.executable,'-m','pip','check'],check=True,timeout=120)
    subprocess.run([str(python),'-c','from openenv.core.generic_client import GenericEnvClient; from PIL import Image; import jsonschema'],check=True,timeout=60)
    atomic_json(root/'ready.json',{'openenv':'0.15.0','python':str(python)})
    atomic_json(Path(args.metrics),{'status':'ready','stage':'openenv_setup'})
except Exception as error:
    atomic_json(Path(args.metrics),{'status':'error','stage':'openenv_setup','error':str(error)})
    traceback.print_exc();sys.exit(1)
