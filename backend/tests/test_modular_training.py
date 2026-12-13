"""Check the extension boundary across Studio and exported notebooks."""
from dataclasses import replace
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from backend.routes.policy import ObjectiveId
from backend.services.pipeline_notebook import sources
from backend.services.posttraining import REGISTRY, catalog, objective_module
from backend.services.posttraining.algorithms import MODULES
from backend.services.posttraining.registry import index_modules


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
@pytest.mark.parametrize('name', REGISTRY)
def test_advertised_algorithm_is_editable_in_both_notebooks(kind, stage, name):
    assert name in {item['id'] for item in catalog()}
    assert TypeAdapter(ObjectiveId).validate_python(name) == name
    files, visible = sources(kind, dict(stage=stage, grpo_algorithm=name, parallel_mode='single'))
    path = objective_module(name).replace('.', '/') + '.py'
    assert path in visible
    assert files[path] == (Path(__file__).resolve().parents[2] / path).read_text(encoding='utf-8')
    for module in MODULES:
        assert module.__name__.replace('.', '/') + '.py' in files


def test_registration_conflicts_and_alias():
    assert TypeAdapter(ObjectiveId).validate_python('drgrpo') == 'dr_grpo'
    with pytest.raises(ValueError, match='Duplicate'):
        index_modules([*MODULES, MODULES[0]])
    for invalid in [dict(id='drgrpo'), dict(id='../test'), dict(version=0),
                    dict(clip_high=float('nan')), dict(advantage=42)]:
        with pytest.raises(ValueError):
            replace(MODULES[0].POLICY, **invalid)


def test_discovery_does_not_initialize_training_frameworks():
    subprocess.run([sys.executable, '-c', """
import sys
from backend.services.posttraining import catalog
assert catalog()
assert not {'torch', 'transformers', 'unsloth'}.intersection(sys.modules)
"""], cwd=Path(__file__).resolve().parents[2], check=True)
