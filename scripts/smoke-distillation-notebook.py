"""Run all three exported LLM distillation notebooks against local HF checkpoints."""
import argparse
from contextlib import chdir
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from IPython.core.interactiveshell import InteractiveShell

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('student', type=Path)
    parser.add_argument('teacher', type=Path)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    student, teacher = str(args.student.resolve()), str(args.teacher.resolve())
    with tempfile.TemporaryDirectory(prefix='mah-kd-') as tmp:
        os.environ.update(MODELS_AT_HOME_ROOT=tmp, CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1')
        from fastapi.testclient import TestClient
        from backend.api import app
        shell = InteractiveShell.instance()
        with TestClient(app) as client, chdir(tmp):
            data = Path(tmp)/'examples.jsonl'
            data.write_text('{"prompt":"The capital of France is","response":" Paris."}\n')
            for method in ('logit_kd','on_policy','minillm'):
                config = dict(student=student,teacher=teacher,method=method,device='cpu' if args.gpu is None else 'cuda',
                              gpu=args.gpu or 0,dataset=str(data),max_steps=2,max_new_tokens=5)
                response = client.post('/api/training/notebook/distillation',json=config)
                assert response.is_success, response.text[:500]
                nb = response.json()
                nbformat.validate(nb)
                for cell in nb['cells']:
                    if cell['cell_type']=='code':
                        shell.run_cell(cell['source']).raise_error()
                assert shell.user_ns['START_TRAINING'] is False
                shell.run_cell('result = pipeline("train")').raise_error()
                root = shell.user_ns['result']
                stats = json.loads((root/'metrics.json').read_text())
                assert stats['status']=='completed' and stats['step']==2
                assert math.isfinite(stats['loss']) and stats['grad_norm']>0
                assert (root/'out/final_model/adapter_model.safetensors').stat().st_size>0
                print('PASS',method,stats['kl_history'],flush=True)


if __name__ == '__main__':
    main()
