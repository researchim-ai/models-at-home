"""A package lock for the selected worker, without importing ML libraries or exporting pip credentials."""

import json
import os
import platform
import pprint
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def roots(kind, cfg):
    names = {'torch', 'safetensors', 'numpy', 'pillow', 'psutil'}
    if cfg.get('workflow_benchmark'):
        names.add('lm-eval')
    if cfg.get('workflow_reasoning_gym'):
        names.add('reasoning-gym')
    if kind == 'jepa':
        return names | {'scipy'}
    names.update(('pydantic', 'filelock'))
    if kind in ('llm', 'vlm', 'vla', 'world'):
        names.update(('fastapi', 'regex'))
    if (
        kind in ('llm', 'vlm', 'distillation')
        or (kind == 'selection' and cfg.get('model'))
        or (
            kind == 'vla'
            and cfg.get('architecture') in ('vlm_action', 'act', 'smolvla', 'pi0', 'openvla')
        )
    ):
        names.update(['transformers', 'accelerate', 'peft', 'torchvision', 'sentencepiece', 'protobuf'])
    if kind in ('llm', 'vlm'):
        names.update(['datasets', 'tensorboard', 'tiktoken'])
    if cfg.get('training_backend') == 'unsloth':
        names.update(['unsloth', 'unsloth-zoo', 'trl'])
    if cfg.get('tuning_method') == 'qlora' or cfg.get('optimizer') == 'adamw_8bit':
        names.add('bitsandbytes')
    if cfg.get('parallel_mode', '').startswith('deepspeed'):
        names.add('deepspeed')
    if cfg.get('policy_rollout_gpu') is not None:
        names.add(cfg.get('policy_rollout_engine', 'vllm'))
    if cfg.get('architecture') in ('act', 'smolvla', 'pi0'):
        names.add('lerobot')
    if cfg.get('online_env', '').startswith('Fetch'):
        names.update(('gymnasium-robotics', 'mujoco'))
    if cfg.get('online_env'):
        names.add('gymnasium')
    return names


def probe(names, optional):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    installed = {canonicalize_name(d.name): d for d in metadata.distributions() if d.name}
    pending = [(n, '') for n in names | (optional & installed.keys())]
    seen = set()
    pins = {}
    missing = set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in seen:
            continue
        seen.add((name, extra))
        dist = installed.get(name)
        if dist is None:
            missing.add(name)
            continue
        if not re.fullmatch('[a-z0-9][a-z0-9.-]*', name):
            raise ValueError('Invalid package name')
        pins[name] = str(Version(dist.version))
        for raw in dist.requires or ():
            dep = Requirement(raw)
            if dep.marker is None or dep.marker.evaluate({'extra': extra}):
                pending.extend((canonicalize_name(dep.name), feature) for feature in {'', *dep.extras})
    return {
        'python': platform.python_version(),
        'system': sys.platform,
        'machine': platform.machine(),
        'packages': dict(sorted(pins.items())),
        'missing': sorted(missing),
        'roots': sorted(names),
    }


def environment(kind, cfg):
    names = roots(kind, cfg)
    optional = set()
    if kind in ('llm', 'vlm', 'distillation', 'selection', 'vla'):
        optional.update(['scipy', 'timm', 'scikit-learn', 'torchao', 'torchcodec', 'av', 'einops'])
    if kind in ('llm', 'vlm'):
        optional.update(['flash-attn', 'xformers', 'liger-kernel', 'bitsandbytes', 'wandb'])
    python = sys.executable
    if kind == 'llm':
        from backend.services.text_environment import python_command

        python = python_command(cfg)
    elif kind == 'vla':
        from backend.services.vla_policies import python_for

        python = python_for(cfg['architecture'])
    elif kind == 'world' or (kind == 'vlm' and cfg.get('architecture') != 'blueprint_vlm'):
        from backend.services.vlm_environment import python_command

        python = python_command()
    if os.path.abspath(python) != os.path.abspath(sys.executable):
        # Only the Studio-configured interpreter can be queried, never a request-supplied path.
        try:
            result = subprocess.run(
                [python, '-I', str(Path(__file__).resolve())],
                text=True,
                input=json.dumps([sorted(names), sorted(optional)]),
                capture_output=True,
                check=True,
                timeout=20,
            )
            return json.loads(result.stdout)
        except subprocess.SubprocessError as exc:
            raise ValueError('Could not inspect the selected training Python') from exc
    return probe(names, optional)


def setup(lock, strict):
    return (
        'INSTALL_DEPENDENCIES = False\nREQUIRE_MATCH = '
        + repr(strict)
        + '\n'
        + 'studio_environment = '
        + pprint.pformat(lock, width=110)
        + '\n'
        + BOOTSTRAP
    )


BOOTSTRAP = r"""import os, platform, subprocess, sys
from importlib import metadata

export_versions = studio_environment['packages']
requirements = [name+'=='+version for name,version in export_versions.items()]
def check_environment(install=False):
    target = (studio_environment['system'], studio_environment['machine'], studio_environment['python'].rsplit('.',1)[0])
    current = (sys.platform, platform.machine(), platform.python_version().rsplit('.',1)[0])
    print('Studio:', target, 'Notebook:', current, 'Torch:', export_versions.get('torch'))
    if current != target and (install or REQUIRE_MATCH):
        raise RuntimeError('Use the same Python minor version, OS and CPU architecture for this lock.')
    if studio_environment['missing']:
        print('Missing at export:', studio_environment['missing'])
        if REQUIRE_MATCH or install:
            raise RuntimeError('Incomplete environment at export. Install missing packages in Studio and re-export.')
    def differences():
        changes = {}
        for name, pinned in export_versions.items():
            try:
                found = metadata.version(name)
            except metadata.PackageNotFoundError:
                found = None
            if found != pinned:
                changes[name] = (pinned, found)
        return changes

    changes = differences()
    if install and changes:
        import re
        import tempfile
        from pathlib import Path
        options = []
        wheel = export_versions.get('torch','').partition('+')[2]
        if re.fullmatch('cu[0-9]+|cpu', wheel):
            options = ['--extra-index-url', 'https://download.pytorch.org/whl/'+wheel]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'requirements.txt'
            path.write_text('\n'.join(requirements)+'\n', encoding='utf-8')
            subprocess.check_call([sys.executable,'-m','pip','install',*options,'-r',str(path)])
        raise RuntimeError('Dependencies installed. Restart the kernel, set INSTALL_DEPENDENCIES=False and run all cells.')
    if changes:
        print('Package differences (Studio, kernel):', changes)
        if REQUIRE_MATCH:
            raise RuntimeError('Restore pinned packages or disable REQUIRE_MATCH for an edited experiment.')
    else:
        print('Verified', len(requirements), 'installed package versions')
    return changes
environment_changes = check_environment(INSTALL_DEPENDENCIES)
"""

if __name__ == '__main__':
    print(json.dumps(probe(*map(set, json.load(sys.stdin)))))
