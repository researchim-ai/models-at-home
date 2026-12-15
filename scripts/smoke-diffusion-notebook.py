"""Execute Studio's native diffusion notebooks in isolation, including the opt-in train cell."""
from contextlib import chdir
from pathlib import Path
import argparse
import json
import math
import os
import sys
import tempfile

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,default=None)
    parser.add_argument('--steps',type=int,default=5)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mah-transport-') as tmp:
        os.environ.update(MODELS_AT_HOME_ROOT=tmp, CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1')
        from fastapi.testclient import TestClient
        from backend.api import app
        from backend.routes.diffusion import PROJECT_ROOT
        from backend.services.diffusion.transport import METHODS
        assert PROJECT_ROOT.resolve() == Path(tmp).resolve()
        shell = InteractiveShell.instance()
        with TestClient(app) as client, chdir(tmp):
            data = client.post('/api/diffusion/examples').json()
            for method in (*METHODS, 'native_unet', 'native_ddpm', 'native_mdlm'):
                kind = 'text' if method == 'native_mdlm' else 'image'
                config = dict(model_id=method,operation='train',device='cuda' if opts.gpu is not None else 'cpu',
                              gpu_ids=[] if opts.gpu is None else [opts.gpu], native_size='nano',
                              image_size=32, dataset_path=data[kind+'_dataset'], validation_path=data[kind+'_validation'],
                              batch_size=4,max_steps=opts.steps,save_every=opts.steps,eval_every=opts.steps,
                              sampling_steps=1 if method=='native_consistency' else 8)
                response = client.post('/api/training/notebook/diffusion',json=config)
                assert response.is_success, response.text[:500]
                notebook = response.json()
                nbformat.validate(notebook)
                for cell in notebook['cells']:
                    if cell['cell_type']=='code':
                        shell.run_cell(cell['source']).raise_error()
                assert shell.user_ns['START_TRAINING'] is False
                shell.run_cell('result = pipeline("train")').raise_error()
                root = shell.user_ns['result']
                metrics = json.loads((root/'metrics.json').read_text())
                assert metrics['current_step']==opts.steps and metrics['device']==config['device']
                assert math.isfinite(metrics['validation_history'][-1]['loss'])
                assert (root/'out/final_model/model.safetensors').stat().st_size>0
                assert (root/f'out/checkpoint-{opts.steps}/optimizer.pt').is_file()
                if kind == 'image':
                    with Image.open(root/'preview/generated.png') as image:
                        assert image.size==(32,32)
                        image.verify()
                print('PASS',method,metrics['gpu_name'] or 'CPU',metrics['peak_allocated_gib'],
                      metrics['loss_history'][0],metrics['loss_history'][-1],flush=True)


if __name__ == '__main__':
    main()
