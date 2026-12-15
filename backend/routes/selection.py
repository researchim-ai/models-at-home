"""Local dataset jobs are independent of active training runs."""
from datetime import datetime
import json
import subprocess
import os
import uuid
from fastapi import APIRouter, HTTPException, Query
from backend.paths import atomic_json, safe_id, runtime_pythonpath
from backend.routes import training
from backend.services import processes
from backend.services.selection.core import Settings, catalog
from backend.services.selection.worker import check

router = APIRouter()
router.get('/methods')(catalog)


def directory():
    return training.PROJECT_ROOT/'.selection'


def job(uid):
    path = safe_id(directory(),uid)
    if not (path/'settings.json').is_file():
        raise HTTPException(404,'Unknown selection job')
    return path


@router.post('/check')
def validate(request: Settings):
    try:
        c = request.local()
        rows = check(c)
        if c.source=='file':
            return dict(rows=rows)
        env = dict(os.environ,PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH','')))
        env.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
        cmd = [training.training_python(c.model_dump()),'-m','backend.services.selection.worker','--inspect']
        result = subprocess.run(cmd,input=c.model_dump_json(),env=env,cwd=training.PROJECT_ROOT,
                                text=True,capture_output=True,timeout=90)
        if result.returncode or not result.stdout.strip():
            raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'Model inspection failed')
        return dict(rows=rows,**json.loads(result.stdout.splitlines()[-1]))
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(408,'Model inspection timed out') from exc
    except (OSError,ValueError) as exc:
        raise HTTPException(400,str(exc)) from exc


@router.post('/jobs')
def start(request: Settings):
    try:
        c = request.local()
        python = training.training_python(c.model_dump())
    except (OSError,ValueError) as exc:
        raise HTTPException(400,str(exc)) from exc
    uid = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    root = directory()/uid
    root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/'settings.json',c.model_dump())
    atomic_json(root/'metrics.json',dict(status='initializing'))
    env = os.environ.copy()
    env.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
    processes.launch(root,[python,'-u','-m','backend.services.selection.worker',str(root)],
                     cwd=training.PROJECT_ROOT,env=env)
    return dict(id=uid)


@router.get('/jobs')
def jobs():
    return sorted((p.parent.name for p in directory().glob('*/settings.json')), reverse=True)[:100]


@router.get('/jobs/{uid}')
def detail(uid:str, offset:int=Query(0,ge=0), round_id:int=Query(0,ge=0,le=8)):
    root = job(uid)
    stats = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    config = json.loads((root/'settings.json').read_text(encoding='utf-8'))
    if stats['status'] in ('initializing','running') and not processes.is_running(root):
        stats = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
        if stats['status'] in ('initializing','running'):
            stats.update(status='error',error='Worker exited before completing selection')
    rows = []
    if stats['status']=='completed':
        path = root/f"round-{round_id or stats['round']}"/'trace.jsonl'
        if not path.is_file():
            raise HTTPException(404,'Unknown selection round')
        if offset<stats['total']:
            with path.with_suffix('.idx').open('rb') as index, path.open('rb') as file:
                index.seek(offset*8)
                file.seek(int.from_bytes(index.read(8),'little'))
                rows = [json.loads(file.readline())]
        stats['trace'] = str(path)
        stats['dataset'] = str(path.parent/'selected.jsonl') if (path.parent/'selected.jsonl').stat().st_size else None
    return dict(**stats,method=config['method'],model=config['model'],rows=rows)


@router.post('/jobs/{uid}/stop')
def stop(uid:str):
    processes.stop(job(uid))
    return dict(success=True)
