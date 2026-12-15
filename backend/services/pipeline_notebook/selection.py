"""Portable selection, scoring and optional STaR adapter training."""
from .bundle import ROOT
from backend.services.rewards.registry import ENABLED
from backend.services.selection.core import Settings
from backend.services.selection.worker import check

DRIVER = """from pathlib import Path
import sys
from backend.services.selection.worker import Settings, check, main

root = Path.cwd()
if sys.argv[1]=='check':
    c = Settings.model_validate_json((root/'settings.json').read_text(encoding='utf-8')).local()
    print('Questions',check(c))
else:
    main(root)
"""


def prepare(raw):
    c = Settings.model_validate(raw).local()
    check(c)
    params = c.model_dump()
    folder = 'backend/services/selection/'
    visible = [folder + name + '.py' for name in ('core','model','worker')]
    rewards = ['backend/services/rewards/'+name+'.py' for name in
               ('__init__','registry','recipe','blend','neural',*ENABLED)]
    files = {}
    for rel in visible + rewards + [folder+'__init__.py', 'backend/__init__.py', 'backend/paths.py',
                                    'backend/services/__init__.py', 'backend/services/lesson.py', 'backend/services/weight_headers.py']:
        path = ROOT / rel
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Unexpected selection source location')
        files[rel] = path.read_text(encoding='utf-8')
    return dict(params,stage='selection'), params, files, visible
