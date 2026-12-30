"""Review, submit, inspect and repeat LLM, VLM and VLA workflows from a completed boundary."""

import os
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.paths import atomic_json, safe_id
from backend.routes import training
from backend.services import processes, quick_start
from backend.services.pipelines.workflow_action import ActionWorkflow
from backend.services.pipelines.workflow_plan import Workflow, review, workflow_request
from backend.services.pipelines.workflow_run import checksum, read

router = APIRouter()
_lock = Lock()


class Launch(Workflow):
    id: str = Field(pattern='^[a-f0-9]{64}$')


class ActionLaunch(ActionWorkflow):
    id: str = Field(pattern='^[a-f0-9]{64}$')


def directory():
    return training.PROJECT_ROOT / '.pipelines'


class Template(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    request: Workflow | ActionWorkflow


class SavedTemplate(Template):
    id: str = Field(pattern='^[a-f0-9]{32}$')
    created: datetime
    version: Literal[1]


def templates():
    for path in (directory() / 'library').glob('*.json'):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            item = SavedTemplate.model_validate(read(path))
        except (OSError, ValueError):
            # One unreadable or incompatible file must not block other templates.
            continue
        if path.stem == item.id:
            yield item.model_dump(mode='json')


@router.get('/library')
def library():
    return sorted(templates(), key=lambda x: x['created'], reverse=True)


@router.post('/library')
def save_template(template: Template):
    # Store only a typed request. A plan must be reviewed again on the current machine.
    with _lock:
        item = template.model_dump()
        for existing in templates():
            if (
                existing['request']['modality'] == template.request.modality
                and existing['name'].casefold() == template.name.casefold()
            ):
                raise HTTPException(409, 'This pipeline name is already in use')
        folder = directory() / 'library'
        folder.mkdir(parents=True, exist_ok=True)
        item.update(id=uuid4().hex, created=datetime.now(UTC).isoformat(), version=1)
        atomic_json(folder / (item['id'] + '.json'), item)
        return {'id': item['id']}


@router.delete('/library/{key}')
def remove_template(key: str):
    with _lock:
        if len(key) != 32 or any(ch not in 'abcdef0123456789' for ch in key):
            raise HTTPException(404, 'Unknown pipeline template')
        path = directory() / 'library' / (key + '.json')
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, 'Unknown pipeline template')
        path.unlink()
        return {'id': key}


@router.get('/benchmark-tasks')
def benchmark_tasks():
    from backend.services.pipelines.workflow_benchmark import SUITE, TASKS

    return [{'id': k, 'name': TASKS[k]['name'], 'metric': TASKS[k]['primary_metric']} for k in SUITE]


def prepare(req):
    try:
        summary, plan, configs = review(req)
        if req.modality == 'vla':
            from backend.services.vla_policies import python_for

            return summary, plan, python_for('native_vla')
        if req.modality == 'vlm':
            from backend.routes.vlm import vlm_python

            return summary, plan, vlm_python()
        return summary, plan, training.training_python(next(iter(configs.values())))
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post('/plan')
def preview(req: Workflow | ActionWorkflow):
    try:
        return prepare(req)[0]
    except HTTPException as exc:
        if isinstance(exc.__cause__, quick_start.Problem):
            return {'issue': exc.detail}
        raise


def submit(req, expected, reuse=None, parent=None):
    with _lock:
        summary, plan, python = prepare(req)
        if summary['id'] != expected:
            raise HTTPException(409, 'Model, data or device plan changed. Review the pipeline again.')
        for job in directory().glob('*/job.json'):
            if (
                processes.is_running(job.parent)
                and req.model_dump().get('device') != 'cpu'
                and read(job)['request'].get('device') != 'cpu'
                and read(job)['summary']['gpu']['id'] == summary['gpu']['id']
            ):
                raise HTTPException(409, 'A pipeline is already running on this GPU.')
        folder = directory() / uuid4().hex
        folder.mkdir(parents=True)
        record = {
            'request': dict(req.model_dump(), gpu=summary['gpu']['id']),
            'plan': plan,
            'summary': summary,
            'reuse': reuse or {},
            'parent': parent,
            'created': datetime.now(UTC).isoformat(),
        }
        if 'evaluate' in (reuse or {}):
            source = locate(parent) / 'comparison.json'
            atomic_json(folder / 'comparison.json', read(source))
            record['reuse']['evaluate']['report'] = str(folder / 'comparison.json')
        atomic_json(folder / 'job.json', record)
        atomic_json(
            folder / 'metrics.json',
            {'status': 'initializing', 'stage': 'data', 'completed': reuse or {}},
        )
        processes.launch(
            folder,
            [python, '-m', 'backend.services.pipelines.workflow_run', str(folder)],
            cwd=training.PROJECT_ROOT,
            env=dict(os.environ, MODELS_AT_HOME_ROOT=str(training.PROJECT_ROOT)),
        )
        return {'id': folder.name}


@router.post('/start')
def start(req: Launch | ActionLaunch):
    return submit(workflow_request(req.model_dump(exclude={'id'})), req.id)


def locate(key):
    folder = safe_id(directory(), key)
    if not (folder / 'job.json').is_file():
        raise HTTPException(404, 'Unknown pipeline')
    return folder


def describe(folder, detail):
    job = read(folder / 'job.json')
    metrics = read(folder / 'metrics.json')
    running = processes.is_running(folder)
    if not running and metrics.get('status') in ('running', 'initializing'):
        metrics.update(status='error', error='Pipeline interrupted')
    item = {
        'id': folder.name,
        'created': job['created'],
        'model': 'Native VLA · ' + job['request']['environment']
        if job['plan'].get('modality') == 'vla'
        else Path(job['plan']['model_path']).name,
        'modality': job['plan'].get('modality', 'llm'),
        'status': metrics['status'],
        'running': running,
        'stage': metrics.get('stage'),
        'parent': job.get('parent'),
    }
    if detail:
        item.update(summary=job['summary'], request=job['request'], metrics=metrics)
        from backend.services.lab.inventory import model_id

        for stage in metrics.get('completed', {}).values():
            if item['modality'] == 'llm' and stage.get('adapter'):
                stage['model_id'] = model_id(Path(stage['adapter']))
        if item['modality'] != 'vla' and 'evaluate' in metrics.get('completed', {}):
            item['comparison'] = read(folder / 'comparison.json')
        result = folder / 'benchmark' / 'result.json'
        if result.is_file():
            from backend.services.pipelines.workflow_benchmark import summary

            item['benchmark'] = summary(result)
    return item


@router.get('/runs')
def history():
    jobs = sorted(directory().glob('*/job.json'), key=lambda f: f.stat().st_mtime, reverse=True)
    return [describe(job.parent, False) for job in jobs[:50] if (job.parent / 'metrics.json').exists()]


@router.get('/runs/{key}')
def detail(key: str):
    return describe(locate(key), True)


@router.post('/runs/{key}/stop')
def stop(key: str):
    folder = locate(key)
    if not processes.is_running(folder):
        return {'id': key}
    processes.stop(folder)
    metrics = read(folder / 'metrics.json')
    if metrics.get('status') != 'completed':
        atomic_json(folder / 'metrics.json', dict(metrics, status='stopped'))
        # Stopping the parent also kills its monitor thread. Finalize only its own
        # child run, including the two-second window before launch returns an ID.
        stage = metrics.get('stage')
        if read(folder / 'job.json').get('plan', {}).get('modality') == 'vla':
            from backend.routes import vla

            for file in vla.RUNS_DIR.glob('vla_*/config.json'):
                try:
                    cfg = read(file)
                except (OSError, ValueError):
                    continue
                if cfg.get('experiment_name') == f'Pipeline {key[:8]} · VLA' and Path(
                    cfg.get('dataset_path', '')
                ).is_relative_to(folder):
                    vla.stop(file.parent.name)
                    status = read(file.parent / 'metrics.json')
                    if status.get('status') != 'completed':
                        atomic_json(file.parent / 'metrics.json', dict(status, status='stopped'))
            return {'id': key}
        if stage in ('sft', 'grpo'):
            child = metrics.get('current', {}).get('run_id')
            candidates = (
                [safe_id(training.RUNS_DIR, child) / 'config.json']
                if child
                else training.RUNS_DIR.glob('*/config.json')
            )
            for path in candidates:
                try:
                    if not child and path.stat().st_mtime < (folder / 'job.json').stat().st_mtime:
                        continue
                    config = read(path)
                except (OSError, ValueError):
                    continue
                if (
                    config.get('dataset_path') == str(folder / 'data' / f'{stage}.jsonl')
                    and config.get('experiment_name') == f'Pipeline {key[:8]} · {stage}'
                    and not processes.is_running(path.parent)
                ):
                    if config.get('stage', '').startswith('vlm_'):
                        from backend.routes.vlm import stop_vlm_training

                        stop_vlm_training(path.parent.name)
                    else:
                        training.stop_training(path.parent.name)
                    break
    return {'id': key}


@router.post('/runs/{key}/repeat/{stage}')
def repeat(key: str, stage: Literal['data', 'sft', 'grpo', 'evaluate', 'benchmark']):
    item = detail(key)
    if item['running'] or stage not in item['summary']['stages']:
        raise HTTPException(409, 'Stop the pipeline or select an enabled stage.')
    if item['modality'] == 'vla' and stage != 'data':
        raise HTTPException(409, 'BC and GRPO share one optimizer. Restart from demonstrations.')
    reuse = {}
    for step in item['summary']['stages']:
        if step == stage:
            break
        if step == 'data':
            continue
        saved = item['metrics'].get('completed', {}).get(step)
        if step == 'evaluate':
            if not saved or not item.get('comparison'):
                raise HTTPException(409, 'Missing comparison. Repeat evaluation.')
            reuse[step] = saved
            continue
        try:
            if not saved or checksum(Path(saved['adapter'])) != saved['sha256']:
                raise ValueError
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f'Missing or changed weights. Repeat {step}.') from exc
        reuse[step] = saved
    return submit(workflow_request(item['request']), item['summary']['id'], reuse, key)
