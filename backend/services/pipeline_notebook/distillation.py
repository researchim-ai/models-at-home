from .bundle import ROOT
from backend.services.distillation.config import Settings

DRIVER = """from pathlib import Path
import sys
from backend.services.distillation.worker import main

main(sys.argv[1], Path('settings.json'), Path('out'), Path('metrics.json'))
"""


def prepare(raw):
    params = Settings.model_validate(raw).local().model_dump()
    folder = 'backend/services/distillation/'
    visible = [folder + name + '.py' for name in ('objectives','config','worker')]
    files = {}
    for rel in visible + [folder+'__init__.py', 'backend/__init__.py', 'backend/paths.py',
                           'backend/services/__init__.py', 'backend/services/lesson.py', 'backend/services/weight_headers.py']:
        path = ROOT / rel
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Unexpected distillation source location')
        files[rel] = path.read_text(encoding='utf-8')
    return dict(params,stage='distillation'), params, files, visible
