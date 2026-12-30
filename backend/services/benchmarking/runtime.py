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


def runtime(probe_memory=False):
    # Probe logical CUDA device 0 in the worker environment. Its physical
    # index can differ under CUDA_VISIBLE_DEVICES, including UUIDs and MIG.
    script = """
import importlib.metadata as metadata
import importlib.util
import json
import sys
import torch
from lm_eval.models.huggingface import HFLM

extensions = {name: importlib.util.find_spec(name) is not None
              for name in ('ifbench', 'evalplus', 'rouge', 'math_verify')}
info = dict(python=sys.executable, harness_version=metadata.version('lm_eval'),
            torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
            extensions=extensions)
if sys.argv[1] == 'cuda' and info['cuda_available']:
    info['cuda_free_gib'] = torch.cuda.mem_get_info(0)[0] / 2**30
print(json.dumps(info))
"""
    try:
        p=subprocess.run([python(),'-c',script,'cuda' if probe_memory else 'runtime'],capture_output=True,text=True,timeout=20)
        if p.returncode:return {'ready':False,'python':python(),'harness_version':None,'detail':'Benchmark runtime probe failed: '+p.stderr[-1500:]}
        result=json.loads(p.stdout.strip().splitlines()[-1])
        result['ready']=result['harness_version']==VERSION
        result['detail']='Ready' if result['ready'] else 'This integration requires '+REQUIREMENT
        return result
    except (OSError,ValueError,subprocess.TimeoutExpired) as error:return {'ready':False,'python':python(),'harness_version':None,'detail':str(error)}


def free_memory(device, cuda_free_gib=None):
    if device == 'cuda' and cuda_free_gib is not None:
        return cuda_free_gib
    available = queue.resources()
    if device == 'cpu':
        return available['free_ram_gib']
    return next((g['free_gib'] for g in available['gpus'] if g['id'] == 0), 0)


def estimate(path,device,context,batch,cuda_free_gib=None):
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
    free=free_memory(device, cuda_free_gib)
    return {'estimated_memory_gib':round(required,2),'free_memory_gib':round(free,2),'appears_to_fit':required<free,
            'weight_bytes':weights,'architecture':config.get('model_type'),'note':'Approximate inference-dtype weights + KV + logits + headroom; not an OOM guarantee. Task prompts may be truncated to the configured context by the harness.'}


def estimate_remote(metadata,device,context,batch,cuda_free_gib=None):
    config=metadata['config'];weights=metadata['weight_bytes'];layers=int(config.get('num_hidden_layers',config.get('n_layer',32)));hidden=int(config.get('hidden_size',config.get('n_embd',4096)));vocab=int(config.get('vocab_size',32000))
    required=(weights*(2 if device=='cpu' else 1.2)+2*layers*hidden*context*batch*(4 if device=='cpu' else 2)+context*batch*vocab*8+1024**3)/2**30
    free=free_memory(device, cuda_free_gib)
    return {'estimated_memory_gib':round(required,2),'free_memory_gib':round(free,2),'appears_to_fit':required<free,'weight_bytes':weights,'architecture':config.get('model_type'),'pre_download':True,'note':'Pre-download approximation from repository metadata. The worker rechecks actual weights and free memory before loading.'}


def restricted_tasks(tasks):
    """Probe each gated repository once, ignoring transient transport failures."""
    from .catalog import TASKS

    repos = {key: TASKS[key]['gated_repo'] for key in tasks if TASKS[key].get('gated_repo')}
    if not repos:
        return []
    from huggingface_hub import HfApi, constants
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    import httpx

    if constants.HF_HUB_OFFLINE or os.environ.get('HF_DATASETS_OFFLINE') == '1':
        return []
    denied = set()
    for repo in dict.fromkeys(repos.values()):
        try:
            HfApi().auth_check(repo, repo_type='dataset')
        except HfHubHTTPError as exc:
            if isinstance(exc, GatedRepoError) or getattr(exc.response, 'status_code', None) in (401, 403):
                denied.add(repo)
        except (OSError, httpx.TransportError):
            # A transport failure is not proof of denied access. Let the harness try its cache.
            continue
    return [key for key, repo in repos.items() if repo in denied]
