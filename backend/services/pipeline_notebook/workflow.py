"""Bundle the same orchestrator, split, adapters, model and evaluation used by Studio."""

from backend.services.pipelines.workflow_plan import review, workflow_request

from .bundle import ROOT, sources

DRIVER = """from pathlib import Path
import sys, atexit
from backend.services import processes
from backend.services.pipelines.workflow_run import read, execute

atexit.register(processes.shutdown)
execute(read(Path("settings.json")),Path("workflow"),check=sys.argv[1]=="check")
"""


def prepare(raw):
    summary, plan, configs = review(workflow_request(raw.get('request')))
    if summary['id'] != raw.get('id'):
        raise ValueError('Inputs have changed. Refresh the pipeline plan.')
    files = {}
    visible = []
    for config in configs.values():
        modules, selected = sources(plan['modality'], config)
        files.update(modules)
        visible.extend(selected)
    for name in ['workflow_data', 'workflow_run']:
        path = 'backend/services/pipelines/' + name + '.py'
        files[path] = (ROOT / path).read_text(encoding='utf-8')
        visible.append(path)
    if plan.get('benchmark'):
        config['workflow_benchmark'] = True
        for name in [
            'pipelines/workflow_benchmark',
            'lab/__init__',
            'lab/model_io',
            *[
                'benchmarking/' + m
                for m in [
                    '__init__',
                    'catalog',
                    'runner',
                    'data_sources',
                    'protocol',
                    'telemetry',
                    'traces',
                    'suites/__init__',
                    'suites/reference',
                    'suites/bbh',
                    'suites/language_and_qa',
                    'suites/modern',
                    'suites/recent',
                ]
            ],
        ]:
            path = 'backend/services/' + name + '.py'
            files[path] = (ROOT / path).read_text(encoding='utf-8')
        visible.append('backend/services/pipelines/workflow_benchmark.py')
    if plan['modality'] == 'vla':
        for name in [
            'pipelines/workflow_action',
            'environments/collector',
            'environments/adapters',
            'environments/transport',
            'environments/simulation/http',
        ]:
            path = 'backend/services/' + name + '.py'
            files[path] = (ROOT / path).read_text(encoding='utf-8')
        visible.extend(
            [
                'backend/services/pipelines/workflow_action.py',
                'backend/services/environments/collector.py',
            ]
        )
    elif plan['modality'] == 'vlm':
        path = 'backend/services/pipelines/workflow_vision.py'
        files[path] = (ROOT / path).read_text(encoding='utf-8')
        visible.append(path)
    elif plan['generator'] != 'multiplication':
        path = 'backend/services/environments/short_answers.py'
        files[path] = (ROOT / path).read_text(encoding='utf-8')
        visible.append(path)
        config['workflow_reasoning_gym'] = True
    return config, plan, files, list(dict.fromkeys(visible))
