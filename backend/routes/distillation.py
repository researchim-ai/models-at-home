"""Distillation has its own input contract and uses the shared LLM run supervisor."""
from datetime import datetime
import json
import os
import subprocess
import uuid
from fastapi import APIRouter, HTTPException
from backend.paths import atomic_json, runtime_pythonpath
from backend.services import processes
from backend.services.distillation.config import Settings
from backend.services.distillation.objectives import catalog, METHODS
from backend.routes import training

router = APIRouter()
router.get('/methods')(catalog)


def launch_settings(request):
    try:
        c = request.local()
        python = training.training_python(c.model_dump())
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    env = dict(os.environ, PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH','')))
    env.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
    return c, [python, '-u', '-m', 'backend.services.distillation.worker'], env


@router.post('/check')
def check(request: Settings):
    c, cmd, env = launch_settings(request)
    try:
        result = subprocess.run(cmd+['--check'], input=c.model_dump_json(), capture_output=True,
                                env=env, text=True, timeout=120, cwd=training.PROJECT_ROOT)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(408, 'Tokenizer and dataset check timed out') from exc
    if result.returncode:
        raise HTTPException(400, result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'Check failed')
    return json.loads(result.stdout.splitlines()[-1])


@router.post('/start')
def start(request: Settings):
    c, cmd, env = launch_settings(request)
    now = datetime.now()
    uid = now.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    root = training.RUNS_DIR / uid
    output = training.PROJECT_ROOT / 'out' / uid
    root.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(c.model_dump(), stage='distillation', run_id=uid, started_at=now.isoformat(),
                  experiment_name=METHODS[c.method][0]+' · '+uid, model_type='hf', base_model_path=c.student,
                  tuning_method=c.tuning, output_dir=str(output))
    atomic_json(root/'config.json', config)
    atomic_json(root/'settings.json', c.model_dump())
    atomic_json(root/'metrics.json', dict(status='initializing', step=0, total_steps=c.max_steps))
    proc = processes.launch(root, cmd+[str(root)], cwd=training.PROJECT_ROOT, env=env)
    training._raise_if_exited_early(proc,root)
    atomic_json(training.RUNS_DIR/'active_run.json', dict(run_id=uid, started_at=now.isoformat(), config=config))
    return dict(run_id=uid)
