"""Downloadable, text-only benchmark model presets and a durable worker handoff."""
import json
import fnmatch
from pathlib import Path
import time
from backend.paths import atomic_json
from backend.services import model_downloads

PRESETS=[
 {'repo_id':'Qwen/Qwen3-0.6B','name':'Qwen3 · 0.6B','parameters_b':.6,'think_end_token':'</think>','family':'reasoning'},
 {'repo_id':'Qwen/Qwen3-1.7B','name':'Qwen3 · 1.7B','parameters_b':1.7,'think_end_token':'</think>','family':'reasoning'},
 {'repo_id':'Qwen/Qwen3-4B-Instruct-2507','name':'Qwen3 · 4B Instruct 2507','parameters_b':4,'think_end_token':'','family':'instructions'},
 {'repo_id':'Qwen/Qwen3-4B-Thinking-2507','name':'Qwen3 · 4B Thinking 2507','parameters_b':4,'think_end_token':'</think>','family':'reasoning'},
 {'repo_id':'Qwen/Qwen3-8B','name':'Qwen3 · 8B','parameters_b':8,'think_end_token':'</think>','family':'reasoning'},
 {'repo_id':'HuggingFaceTB/SmolLM3-3B','name':'SmolLM3 · 3B','parameters_b':3,'think_end_token':'</think>','family':'general'},
]
PATTERNS=['*.safetensors','*.json','tokenizer.*','vocab.*','merges.*','*.model','*.tiktoken','special_tokens_map.json','added_tokens.json']


def inspect(repo_id,revision='main'):
    from huggingface_hub import HfApi,hf_hub_download
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(repo_id)
    info=HfApi().model_info(repo_id,revision=revision or 'main',files_metadata=True)
    weights=[f for f in info.siblings if f.rfilename.endswith('.safetensors') and '/' not in f.rfilename]
    if not weights:raise ValueError('Choose a full text model with safetensors weights, not an adapter, GGUF or quantization-only repository')
    config_path=Path(hf_hub_download(repo_id,'config.json',revision=info.sha))
    if config_path.stat().st_size>8*2**20:raise ValueError('Model config exceeds 8 MiB')
    config=json.loads(config_path.read_text())
    if 'vision_config' in config or config.get('is_encoder_decoder') or any('ConditionalGeneration' in a for a in config.get('architectures',[])):
        raise ValueError('This runner needs a text causal LM; select a compatible model')
    if config.get('quantization_config'):raise ValueError('Select unquantized full weights for this benchmark loader; quantized exports require a different runtime')
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if config.get('model_type') not in CONFIG_MAPPING:raise ValueError('Model architecture is unsupported by the installed Transformers; update the compatible backend environment before downloading weights')
    files=[f.rfilename for f in info.siblings if '/' not in f.rfilename and any(fnmatch.fnmatchcase(f.rfilename,p) for p in PATTERNS)]
    if len(files)>1024:raise ValueError('Model snapshot contains too many root files')
    return {'files':files,'repo_id':repo_id,'revision':info.sha,'config':config,'weight_bytes':sum(f.size or 0 for f in weights)}


def resolve(c,output,progress,cancelled):
    """The same owned worker downloads then benchmarks, independent of the open tab."""
    if not c.get('model_repo_id'):return c
    metadata=inspect(c['model_repo_id'],c.get('model_revision') or 'main')
    native=metadata['config'].get('max_position_embeddings',metadata['config'].get('n_positions'))
    if isinstance(native,int) and c['context_tokens']>native:raise ValueError(f"Requested context {c['context_tokens']} exceeds model context {native}. Reduce context before downloading weights.")
    from .runtime import runtime
    rt=runtime()
    if c['device']=='cuda' and not rt.get('cuda_available'):raise ValueError('CUDA unavailable in this worker; select CPU before downloading weights')
    spec=dict(repo_id=metadata['repo_id'],revision=metadata['revision'],patterns=metadata['files'])
    root=Path(c['workspace_root']);job=model_downloads.ensure(root,spec,start=True)
    while job['status'] in ('queued','downloading'):
        if cancelled():model_downloads.cancel(root,job['id']);raise InterruptedError('Stopped during model download')
        progress({'status':'running','phase':'downloading_model','download_id':job['id'],'download_bytes':job.get('completed_bytes',0),'download_total_bytes':job.get('total_bytes',0),'download_file':job.get('current_file','')})
        time.sleep(.5);job=model_downloads.get(root,job['id'])
    if job['status']!='ready':raise ValueError(job.get('error') or 'Model download did not complete')
    resolved={**c,'model_path':job['path'],'model_revision':metadata['revision'],'model_download_id':job['id']}
    # Update only an owned laboratory run config. It now points to the exact snapshot.
    config_file=Path(output).parent/'config.json'
    if config_file.is_file():
        stored=json.loads(config_file.read_text())
        if stored.get('task')=='benchmarking':atomic_json(config_file,{**stored,**resolved})
    return resolved
