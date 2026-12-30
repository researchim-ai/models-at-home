"""Local self-supervised experiments with isolated workers and portable exports."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.paths import atomic_json, get_project_root, safe_id, runtime_pythonpath
from backend.services import processes
from backend.services.jepa.catalog import METHODS
from backend.services.runtime_environment import python_command

router = APIRouter()
PROJECT_ROOT = get_project_root(Path(__file__).resolve().parents[2] / 'models-at-home')
CODE = Path(__file__).resolve().parents[1] / 'services' / 'jepa'


@router.get('/components')
def components():
    from backend.services.vision_components import available
    return available(PROJECT_ROOT)


class Recipe(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    method: str = 'ijepa'
    source: Literal['demo', 'folder'] = 'demo'
    dataset_path: str = ''
    device: Literal['cpu', 'cuda'] = 'cpu'
    gpu: int = Field(0, ge=0, le=127)
    steps: int = Field(100, ge=1, le=100000)
    batch_size: int = Field(8, ge=2, le=64)
    lr: float = Field(.0003, gt=0, le=.1)
    seed: int = Field(42, ge=0, le=2**32-1)
    blocks: int = Field(8, ge=1, le=15)
    ema: float = Field(.996, gt=0, lt=1)
    alpha: float = Field(.5, gt=0, le=5)
    regularization: float = Field(.02, gt=0, lt=1)

    def settings(self):
        method = METHODS.get(self.method)
        if not method:
            raise HTTPException(422, 'Unknown JEPA method')
        cfg = self.model_dump()
        if self.source == 'folder':
            if not self.dataset_path.strip():
                raise HTTPException(422, 'Select a dataset directory')
            cfg['dataset_path'] = str((PROJECT_ROOT / Path(self.dataset_path).expanduser()).resolve())
        else:
            cfg['dataset_path'] = ''
        return dict(cfg, family=method['family'], frames=method['frames'])


def worker(directory, cfg):
    atomic_json(directory / 'config.json', cfg)
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               PYTHONPATH=runtime_pythonpath(os.environ.get('PYTHONPATH', '')),
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(cfg['gpu']) if cfg['device']=='cuda' else '')
    return [python_command(), '-m', 'backend.services.jepa.worker', str(directory)], env


@router.get('/catalog')
def catalog():
    return METHODS


@router.post('/preflight')
def check(req: Recipe):
    cfg = req.settings()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        cmd, env = worker(directory, cfg)
        try:
            subprocess.run(cmd + ['--probe'], env=env, timeout=120, capture_output=True)
        except subprocess.TimeoutExpired:
            raise HTTPException(408, 'JEPA preflight exceeded 120 seconds')
        path = directory / 'metrics.json'
        if not path.exists():
            raise HTTPException(500, 'JEPA worker exited before reporting')
        report = json.loads(path.read_text())
        if 'error' in report:
            raise HTTPException(422, report['error'])
        return report


@router.post('/jobs')
def start(req: Recipe):
    cfg = req.settings()
    directory = PROJECT_ROOT / '.jepa' / uuid4().hex
    directory.mkdir(parents=True)
    cmd, env = worker(directory, cfg)
    atomic_json(directory / 'metrics.json', dict(status='starting'))
    processes.launch(directory, cmd, cwd=PROJECT_ROOT, env=env)
    return dict(id=directory.name)


def job(key):
    directory = safe_id(PROJECT_ROOT / '.jepa', key)
    if not (directory / 'metrics.json').is_file():
        raise HTTPException(404, 'Unknown JEPA run')
    return directory


@router.get('/jobs')
def jobs():
    paths = (PROJECT_ROOT / '.jepa').glob('*/metrics.json')
    rows = []
    for p in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        if p.parent.is_symlink() or p.is_symlink():
            continue
        metrics = json.loads(p.read_text())
        history = metrics.pop('history', [])
        if metrics['status'] in ('starting', 'running') and not processes.is_running(p.parent):
            metrics.update(status='error', error='Worker exited unexpectedly')
        rows.append(dict(id=p.parent.name, config=json.loads((p.parent/'config.json').read_text()),
                         last=history[-1] if history else None, **metrics))
    return rows


@router.get('/jobs/{key}')
def details(key: str):
    directory = job(key)
    data = json.loads((directory/'metrics.json').read_text())
    if data['status'] == 'completed':
        data['output'] = str(directory)
    return data


@router.get('/jobs/{key}/encoder')
def export_encoder(key: str):
    from io import BytesIO
    from zipfile import ZipFile

    directory = job(key)
    if json.loads((directory / 'metrics.json').read_text()).get('status') != 'completed':
        raise HTTPException(409, 'Encoder is not ready')
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name in ('encoder.json', 'encoder.safetensors'):
            path = directory / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
                raise HTTPException(404, 'Missing or invalid encoder artifact')
            archive.write(path, name)
        for name in ('embed.py', 'model.py', 'runtime.py'):
            archive.write(CODE / name, name)
    return Response(content=buffer.getvalue(), media_type='application/zip',
                    headers={'Content-Disposition': 'attachment; filename="jepa-encoder.zip"'})


@router.post('/jobs/{key}/stop')
def stop(key: str):
    processes.stop(job(key))
    return {'ok': True}


@router.post('/notebook')
def notebook(req: Recipe, lang: Literal['ru','en'] = 'ru'):
    from backend.services.pipeline_notebook.environment import environment, setup
    cfg = req.settings()
    lock = environment('jepa', cfg)
    info = METHODS[req.method]
    cells = []

    def cell(source, kind='code'):
        row = dict(id=f'jepa-{len(cells)}', cell_type=kind, source=source, metadata={})
        if kind == 'code':
            row.update(outputs=[], execution_count=None)
        cells.append(row)

    cell(f"# [{info['name']}]({info['paper']})\n\n{info[lang]}\n\n{info['formula']}\n\n"
         "Compact ViT · RGB 64×64 · 64D. Python 3.11+, torch, numpy, Pillow, safetensors, scipy.", 'markdown')
    cell('Use INSTALL_DEPENDENCIES=True only in a clean kernel to install the pinned packages. Restart afterwards. Run All trains the encoder.', 'markdown')
    cell(setup(lock, True))
    cell('config = ' + repr(cfg) + '\n# GPU indices are local to this kernel.\n'
         'if config["device"] == "cuda": config["device"] = f"cuda:{config[\'gpu\']}"')
    for source in ('model.py', 'runtime.py'):
        cell((CODE/source).read_text(encoding='utf8'))
    cell("from uuid import uuid4\noutput = Path('jepa-' + uuid4().hex[:8])\n"
         "encoder, history = train(config, build, output)\nprint(output, history[-1])")
    cell("from safetensors.torch import load_file\n"
         "restored = Encoder(config['frames'], config['family'])\n"
         "restored.load_state_dict(load_file(output / 'encoder.safetensors'))\n"
         "restored.eval()\nwith torch.no_grad():\n"
         "    sample = decode(samples(config)[0], config['frames'])\n"
         "    print(restored(sample[None]).shape)")
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        studio=dict(environment=lock,kind='jepa',run_all=True),
        kernelspec=dict(display_name='Python 3', language='python', name='python3')))


class Evaluation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    encoder: str = Field(max_length=128)
    previews: bool = False
    source: Literal['demo', 'folder'] = 'demo'
    dataset_path: str = ''
    k: int = Field(default=5, ge=1, le=100)
    batch_size: int = Field(default=2, ge=1, le=32)
    device: Literal['cpu', 'cuda'] = 'cpu'
    gpu: int = Field(default=0, ge=0, le=127)


@router.get('/encoders')
def encoders():
    from backend.services.jepa.catalog import PRETRAINED
    return PRETRAINED


@router.post('/evaluations')
def assess(req: Evaluation):
    cfg = req.model_dump()
    spec = encoders().get(req.encoder)
    if req.source == 'folder':
        if not req.dataset_path.strip():
            raise HTTPException(422, 'Select a labeled dataset directory')
        cfg['dataset_path'] = str((PROJECT_ROOT / Path(req.dataset_path).expanduser()).resolve())
    else:
        cfg['dataset_path'] = ''
    if spec:
        cfg.update(frames=spec['frames'], revision=spec['revision'], repo=spec['repo'])
    else:
        run = job(req.encoder)
        if details(req.encoder)['status'] != 'completed' or not (run / 'encoder.safetensors').is_file():
            raise HTTPException(409, 'Encoder is not ready')
        saved = json.loads((run / 'config.json').read_text())
        method = METHODS[saved['method']]
        cfg.update(directory=str(run), family=method['family'], frames=method['frames'], method=saved['method'])
    directory = PROJECT_ROOT / '.jepa-evals' / uuid4().hex
    directory.mkdir(parents=True)
    cmd, env = worker(directory, cfg)
    atomic_json(directory / 'metrics.json', dict(status='starting'))
    processes.launch(directory, cmd + ['--evaluate'], cwd=PROJECT_ROOT, env=env)
    return dict(id=directory.name)


def evaluation_path(key):
    directory = safe_id(PROJECT_ROOT / '.jepa-evals', key)
    if not (directory / 'metrics.json').is_file():
        raise HTTPException(404, 'Unknown evaluation')
    return directory


@router.get('/evaluations')
def evaluations():
    paths = (PROJECT_ROOT / '.jepa-evals').glob('*/metrics.json')
    rows = []
    for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        if path.parent.is_symlink() or path.is_symlink():
            continue
        metrics = json.loads(path.read_text())
        if metrics['status'] not in ('completed', 'error', 'stopped') and not processes.is_running(path.parent):
            metrics.update(status='error', error='Evaluation worker exited unexpectedly')
        cfg = json.loads((path.parent / 'config.json').read_text())
        rows.append(dict(id=path.parent.name, encoder=cfg['encoder'], source=cfg['source'], **metrics))
    return rows


@router.post('/evaluations/{key}/stop')
def stop_evaluation(key: str):
    processes.stop(evaluation_path(key))
    return {'ok': True}


@router.get('/evaluations/{key}/preview/{index}')
def evaluation_preview(key: str, index: int):
    from fastapi.responses import FileResponse
    directory = evaluation_path(key)
    path = directory / f'preview-{index}.jpg'
    if (json.loads((directory / 'metrics.json').read_text())['status'] != 'completed'
            or path.is_symlink() or not path.is_file()):
        raise HTTPException(404, 'Preview unavailable')
    return FileResponse(path, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.get('/evaluations/{key}/{artifact}')
def evaluation_file(key: str, artifact: Literal['report', 'features']):
    from fastapi.responses import FileResponse
    directory = evaluation_path(key)
    path = directory / ('features.npz' if artifact == 'features' else 'report.json')
    if (json.loads((directory / 'metrics.json').read_text())['status'] != 'completed'
            or path.is_symlink() or not path.is_file()):
        raise HTTPException(409, 'Results are not ready')
    return FileResponse(path, filename=path.name)
