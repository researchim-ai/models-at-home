"""Run three exported selection notebooks and consume their data with Studio SFT."""
from contextlib import chdir
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

import nbformat
from IPython.core.interactiveshell import InteractiveShell

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO),str(REPO/'models-at-home')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('--gpu',type=int,default=0)
    args = parser.parse_args()
    model = str(args.model.resolve())
    with tempfile.TemporaryDirectory(prefix='mah-selection-') as tmp:
        os.environ.update(MODELS_AT_HOME_ROOT=tmp, CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1')
        from fastapi.testclient import TestClient
        from backend.api import app
        shell = InteractiveShell.instance()
        examples = []
        with TestClient(app) as client, chdir(tmp):
            for method in ('rejection','best_of_n','star'):
                data = Path(tmp)/'tasks.jsonl'
                question = 'What is 2 + 2?' if method=='star' else 'What is 2 + 2? Reply with only one digit.'
                data.write_text(json.dumps(dict(prompt=question,reference='4'))+'\n')
                config = dict(model=model,dataset=str(data),source='generate',gpu=args.gpu,
                              n=2,max_tokens=96,temperature=.45,method=method)
                inspection = client.post('/api/training/selection/check',json=config)
                assert inspection.is_success,inspection.text
                assert inspection.json()['base_gib']>0
                print('Memory',inspection.json(),flush=True)
                response = client.post('/api/training/notebook/selection',json=config)
                assert response.is_success,response.text[:300]
                nb = response.json()
                nbformat.validate(nb)
                for cell in nb['cells']:
                    if cell['cell_type']=='code':
                        shell.run_cell(cell['source']).raise_error()
                assert shell.user_ns['START_TRAINING'] is False
                shell.run_cell('result = pipeline("train")').raise_error()
                root = shell.user_ns['result']
                stats = json.loads((root/'metrics.json').read_text())
                assert stats['status']=='completed' and stats['accepted']>0
                if method=='star':
                    assert len(stats['history'])==2
                    for row in stats['history']:
                        assert (Path(row['adapter'])/'adapter_model.safetensors').stat().st_size>0
                examples.append(stats['dataset'])
                print('PASS',method,stats['history'],flush=True)

            from homellm.training.sft import SFTDataset
            from transformers import AutoTokenizer,AutoModelForCausalLM
            from peft import get_peft_model,LoraConfig
            import torch
            tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
            base = AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16,local_files_only=True,use_safetensors=True)
            student = get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',target_modules='all-linear',r=8))
            student.to(f'cuda:{args.gpu}').train()
            params = [p for p in student.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params,lr=.0001)
            for path in examples:
                ds = SFTDataset(path,tok,seq_len=256,sft_columns={'format':'chat'},chat_template=tok.chat_template)
                batch = {k:torch.as_tensor(v,device=student.device)[None] for k,v in next(iter(ds)).items()}
                assert (batch['labels']!=-100).any()
                optimizer.zero_grad()
                loss = student(**batch).loss
                loss.backward()
                assert torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)>0
                optimizer.step()
                print('PASS SFT',loss.item(),flush=True)


if __name__=='__main__':
    main()
