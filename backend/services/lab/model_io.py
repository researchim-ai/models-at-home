"""Local-only text model loading, plus an explicitly random teaching model."""
import math
from pathlib import Path
from types import SimpleNamespace


def load(c):
    import torch
    import psutil
    torch.set_num_threads(2);torch.manual_seed(c.get('seed',42))
    device=c.get('device','cpu')
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA is unavailable; choose CPU explicitly')
    if c.get('model_path')=='demo':
        model,tokenizer=demo()
    else:
        artifact=Path(c['model_path']).expanduser().resolve()
        adapter = artifact if c.get('_adapter_base') else None
        path = Path(c['_adapter_base']) if adapter else artifact
        if not path.is_dir():raise ValueError('Choose a local model directory')
        if (path/'adapter_config.json').is_file() and not (path/'config.json').is_file():raise ValueError('Choose a full local model; adapter-only artifacts need their base model or a merged export')
        files=list(path.glob('*.safetensors'))+list(path.glob('pytorch_model*.bin'))
        if adapter:
            files.append(adapter/'adapter_model.safetensors')
        weight_bytes=sum(p.stat().st_size for p in files)
        if not files:raise ValueError('No local model weights were found')
        available=torch.cuda.mem_get_info()[0] if device=='cuda' else psutil.virtual_memory().available
        target_bytes=weight_bytes*(2 if device=='cpu' else 1)
        if all(p.suffix=='.safetensors' for p in files):
            from safetensors import safe_open
            parameters=0
            for file in files:
                with safe_open(str(file),framework='pt',device='cpu') as tensors:
                    parameters+=sum(math.prod(tensors.get_slice(key).get_shape()) for key in tensors.keys())
            target_bytes=parameters*(4 if device=='cpu' else 2)
        required=target_bytes*1.25+(256*2**20 if device=='cpu' else 512*2**20)
        if required>available:raise ValueError('Insufficient free memory for conservative model loading; unload other models or choose a smaller checkpoint')
        from transformers import AutoModelForCausalLM,AutoTokenizer,PreTrainedModel
        import homellm.models
        tokens=adapter if adapter and (adapter/'tokenizer_config.json').is_file() else path
        tokenizer=AutoTokenizer.from_pretrained(str(tokens),local_files_only=True,trust_remote_code=False)
        import json
        model_type=json.loads((path/'config.json').read_text()).get('model_type')
        loader=AutoModelForCausalLM
        if model_type in ('homellm_blueprint','homellm','homellm_moe','gpt2_home'):
            from backend.services.custom_models import model_classes
            _,loader=model_classes(model_type)
        model=loader.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32 if device=='cpu' else torch.float16)
        if adapter:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,str(adapter),local_files_only=True,is_trainable=False)
    model.to(device);model.eval()
    return model,tokenizer,device


def encode(tokenizer,text,max_tokens):
    ids=tokenizer.encode(text,add_special_tokens=True)
    if not ids:raise ValueError('Input tokenizes to an empty sequence')
    if len(ids)>max_tokens:raise ValueError(f'Input has {len(ids)} tokens; the selected context limit is {max_tokens}. Shorten the example; no silent truncation is applied.')
    return ids


def demo():
    import torch
    from torch import nn
    class Tokenizer:
        def encode(self,text,add_special_tokens=True):return [b+1 for b in text.encode('utf-8')]
        def decode(self,ids,**kwargs):return bytes(max(0,min(255,i-1)) for i in ids if i).decode('utf-8',errors='replace')
    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(32);self.attention=nn.MultiheadAttention(32,4,batch_first=True);self.mlp=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
        def forward(self,x):
            z=self.norm(x);mask=torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).triu(1)
            x=x+self.attention(z,z,z,attn_mask=mask,need_weights=False)[0]
            return x+self.mlp(x)
    class Demo(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(257,32);self.blocks=nn.ModuleList([Block(),Block()]);self.head=nn.Linear(32,257)
        def get_input_embeddings(self):return self.embedding
        def forward(self,input_ids=None,inputs_embeds=None,**kwargs):
            x=self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
            for block in self.blocks:x=block(x)
            return SimpleNamespace(logits=self.head(x))
    return Demo(),Tokenizer()
