"""The developer CLI must never modify the live catalog during tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from backend.services.posttraining.__main__ import PACKAGE, ROOT, scaffold


@pytest.fixture
def library(tmp_path):
    shutil.copytree(ROOT / PACKAGE.parent, tmp_path / PACKAGE.parent,
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'backend/services/lesson.py', tmp_path / 'backend/services')
    (tmp_path / 'backend/tests').mkdir()
    return tmp_path


@pytest.mark.parametrize('name', ['../file', 'class', 'grpo', 'drgrpo', 'nul', '1test', 'bad-name'])
def test_invalid_names_leave_catalog_unchanged(library, name):
    manifest = library / PACKAGE / '__init__.py'
    original = manifest.read_bytes()
    with pytest.raises(ValueError):
        scaffold(library, name, 'Test')
    assert manifest.read_bytes() == original


def test_conflicting_test_is_never_overwritten(library):
    existing = library / 'backend/tests/test_objective_conflict.py'
    existing.write_text('# previously created')
    with pytest.raises(FileExistsError):
        scaffold(library, 'conflict', 'Test')
    assert existing.read_text() == '# previously created'
    assert not (library / PACKAGE / 'conflict.py').exists()
    assert not (library / PACKAGE / '.scaffold.lock').exists()
    scaffold(library, 'another', 'Test')


def test_cli_in_isolated_package(library):
    def run(*args):
        return subprocess.run([sys.executable, '-m', 'backend.services.posttraining', *args],
                              cwd=library, check=True, capture_output=True, text=True,
                              env={**os.environ, 'PYTHONPATH': str(library), 'PYTHONUTF8': '1'}).stdout

    # Regular packages avoid falling back to an installed Studio on sys.path.
    for folder in ('backend', 'backend/services'):
        (library / folder / '__init__.py').touch()
    (library / PACKAGE / 'unlisted.py').write_text('raise RuntimeError("not enabled")')
    run('new', 'my_method', '--label', "Researcher's method")
    entry = next(row for row in json.loads(run('list', '--json')) if row['id'] == 'my_method')
    assert entry['label'] == "Researcher's method"
    assert entry['native_only']
    assert entry['guide']['ru']['experiment'] and entry['guide']['en']['diagnostic']
    assert entry['module'].endswith('.algorithms.my_method')
    test = library / 'backend/tests/test_objective_my_method.py'
    compile(test.read_text(encoding='utf-8'), str(test), 'exec')
