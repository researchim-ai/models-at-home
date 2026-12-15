"""Portable native diffusion pipelines with no dependency on the Studio server."""
from pathlib import Path

DRIVER = '''import json, os, sys
from pathlib import Path
from backend.services.diffusion.config import DiffusionRequest
from backend.services.diffusion.catalog import model_info

config = DiffusionRequest.model_validate(json.loads(Path('settings.json').read_text(encoding='utf-8'))).model_dump()
info = model_info(config['model_id'])
if info['repo_id'] or config['operation'] != 'train':
    raise ValueError('Select a native training pipeline')
if config['device'] == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
elif config['gpu_ids']:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['gpu_ids'][0])
from backend.services.diffusion.runtime import probe, train, generate

for check in probe(config)['checks']:
    print(check, flush=True)
if sys.argv[1] == 'train':
    config['output_dir'] = str(Path('out').resolve())
    metrics = Path('metrics.json')
    result = train(config, metrics)
    print('Export', result['export_path'], 'Loss', result['loss_history'][-1], flush=True)
    if info['kind'] == 'image':
        sample = generate(dict(config,model_path=result['export_path']), 'preview')
        print('Sample', sample['image_path'])
'''


def sources():
    root = Path(__file__).resolve().parents[3]
    package = 'backend/services/diffusion/'
    visible = [package+name+'.py' for name in ('data','models','transport','runtime')]
    files = {}
    for name in visible + ['backend/__init__.py','backend/paths.py','backend/services/__init__.py',
                           'backend/services/lesson.py',package+'__init__.py',package+'catalog.py',package+'config.py']:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Unexpected diffusion source location')
        files[name] = path.read_text(encoding='utf-8')
    return files, visible


def prepare(raw):
    from backend.routes.diffusion import DiffusionRequest, normalize
    from backend.services.diffusion.catalog import model_info
    params = normalize(DiffusionRequest.model_validate(raw))
    info = model_info(params['model_id'])
    if info['repo_id'] or params['operation'] != 'train':
        raise ValueError('Only native diffusion training can be exported')
    if not params['dataset_path'] or not Path(params['dataset_path']).exists():
        raise ValueError('Choose an existing training dataset')
    for key in ('validation_path','resume_from_checkpoint'):
        if params[key] and not Path(params[key]).exists():
            raise ValueError('Missing '+key)
    return dict(params,stage='diffusion'), params
