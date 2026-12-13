"""Lightweight readiness checks; the API never imports torch or the harness."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from backend.services.lab import queue
from .catalog import REQUIREMENT,VERSION


def python():return os.environ.get('MAH_LAB_PYTHON') or sys.executable


def runtime():
    script="import json,sys,torch,lm_eval,importlib.metadata as m; from lm_eval.models.huggingface import HFLM; import importlib.util as u; extensions={k:bool(u.find_spec(k)) for k in ['ifbench','evalplus','rouge','math_verify']}; print(json.dumps({'python':sys.executable,'harness_version':m.version('lm_eval'),'torch_version':torch.__version__,'cuda_available':torch.cuda.is_available(),'extensions':extensions}))"
    try:
        p=subprocess.run([python(),'-c',script],capture_output=True,text=True,timeout=10)
        if p.returncode:return {'ready':False,'python':python(),'harness_version':None,'detail':'Install '+REQUIREMENT+' in the benchmark worker environment. Runtime probe: '+p.stderr[-1500:]}
        result=json.loads(p.stdout.strip().splitlines()[-1]);result['ready']=result['harness_version']==VERSION
        result['detail']='Ready' if result['ready'] else 'This integration requires '+REQUIREMENT
        return result
    except (OSError,ValueError,subprocess.TimeoutExpired) as error:return {'ready':False,'python':python(),'harness_version':None,'detail':str(error)}


def estimate(path,device,context,batch):
    folder=Path(path);weights=sum(f.stat().st_size for pattern in ('*.safetensors','pytorch_model*.bin') for f in folder.glob(pattern))
    config=json.loads((folder/'config.json').read_text())
    layers=config.get('num_hidden_layers',config.get('n_layer',32));hidden=config.get('hidden_size',config.get('n_embd',4096))
    # Read safetensors shapes without loading tensors; disk dtype may differ from inference dtype.
    tensors=list(folder.glob('*.safetensors'));target_bytes=weights*(2 if device=='cpu' else 1.2)
    if tensors and not list(folder.glob('pytorch_model*.bin')):
        from safetensors import safe_open
        parameters=0
        for file in tensors:
            with safe_open(str(file),framework='numpy') as values:
                parameters+=sum(math.prod(values.get_slice(key).get_shape()) for key in values.keys())
        target_bytes=parameters*(4 if device=='cpu' else 2)
    vocab=int(config.get('vocab_size',32000))
    # Include full-sequence logits/softmax: large vocabularies matter even at batch=1.
    logits=context*batch*vocab*8
    kv=2*int(layers)*int(hidden)*context*batch*(4 if device=='cpu' else 2)
    required=(target_bytes*1.2+kv+logits+1024**3)/2**30
    available=queue.resources();free=available['free_ram_gib'] if device=='cpu' else next((g['free_gib'] for g in available['gpus'] if g['id']==0),0)
    return {'estimated_memory_gib':round(required,2),'free_memory_gib':round(free,2),'appears_to_fit':required<free,
            'weight_bytes':weights,'architecture':config.get('model_type'),'note':'Approximate inference-dtype weights + KV + logits + headroom; not an OOM guarantee. Task prompts may be truncated to the configured context by the harness.'}


def estimate_remote(metadata,device,context,batch):
    config=metadata['config'];weights=metadata['weight_bytes'];layers=int(config.get('num_hidden_layers',config.get('n_layer',32)));hidden=int(config.get('hidden_size',config.get('n_embd',4096)));vocab=int(config.get('vocab_size',32000))
    required=(weights*(2 if device=='cpu' else 1.2)+2*layers*hidden*context*batch*(4 if device=='cpu' else 2)+context*batch*vocab*8+1024**3)/2**30
    available=queue.resources();free=available['free_ram_gib'] if device=='cpu' else next((g['free_gib'] for g in available['gpus'] if g['id']==0),0)
    return {'estimated_memory_gib':round(required,2),'free_memory_gib':round(free,2),'appears_to_fit':required<free,'weight_bytes':weights,'architecture':config.get('model_type'),'pre_download':True,'note':'Pre-download approximation from repository metadata. The worker rechecks actual weights and free memory before loading.'}
