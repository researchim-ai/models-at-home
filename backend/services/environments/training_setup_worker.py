"""Install compatible optional SDKs in the shared Studio Python."""
import argparse
from pathlib import Path
import subprocess
import sys
import traceback
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json


def install(kind,root,metrics):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);(root/'ready.json').unlink(missing_ok=True)
    if kind=='gem' and not ((3,10)<=sys.version_info[:2]<=(3,12)):
        raise ValueError('GEM 0.1.0 needs Python 3.10–3.12. Repair the shared Studio environment with Python 3.12.')
    if kind=='harbor' and sys.version_info[:2]<(3,12):
        raise ValueError('Harbor 0.27.0 needs Python 3.12 or newer. Repair the shared Studio environment with Python 3.12.')
    from backend.services.runtime_environment import pip_install_command, package_install_lock
    python=Path(sys.executable)
    atomic_json(metrics,{'status':'installing_dependencies','python':str(python)})
    common=['Pillow>=10,<14','psutil>=5,<8','huggingface_hub>=1.0,<2']
    if kind=='gem':
        from backend.services.gem_compat import build_wheel
        wheel=build_wheel(root/'wheels')
        dependencies=[str(wheel),'math-verify[antlr4-9-3]==0.9.0','reasoning-gym==0.1.23','msgspec==0.19.0']
        check='import gem, gem.envs; env=gem.make("game:GuessTheNumber-v0-easy"); env.reset(seed=42)'
    else:
        dependencies=['harbor==0.27.0']
        check='from harbor.trial.trial import Trial; from harbor.models.trial.config import TrialConfig'
    with package_install_lock():
        subprocess.run(pip_install_command(common+dependencies),check=True,timeout=1800)
        subprocess.run([sys.executable,'-m','pip','check'],check=True,timeout=120)
    atomic_json(metrics,{'status':'checking_imports'})
    subprocess.run([str(python),'-c',check],check=True,timeout=120)
    atomic_json(root/'ready.json',{'runtime':kind,'version':'0.1.0' if kind=='gem' else '0.27.0','python':str(python)})
    atomic_json(metrics,{'status':'ready'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['gem','harbor'],required=True);p.add_argument('--root',required=True);p.add_argument('--metrics',required=True)
    args=p.parse_args()
    try:install(args.kind,args.root,Path(args.metrics))
    except Exception as error:
        atomic_json(Path(args.metrics),{'status':'error','error':str(error)});traceback.print_exc();sys.exit(1)
