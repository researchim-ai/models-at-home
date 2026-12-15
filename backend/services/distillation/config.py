import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .objectives import METHODS


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, str_strip_whitespace=True)
    method: str
    student: str = Field(min_length=1, max_length=2048)
    teacher: str = Field(min_length=1, max_length=2048)
    dataset: str = Field(min_length=1, max_length=2048)
    tuning: Literal['full', 'lora'] = 'lora'
    device: Literal['cpu', 'cuda'] = 'cuda'
    gpu: int = Field(default=0, ge=0, le=255)
    max_steps: int = Field(default=50, ge=1, le=100000)
    context: int = Field(default=512, ge=2, le=8192)
    max_new_tokens: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-4, gt=0, le=.01)
    temperature: float = Field(default=1, ge=.25, le=10)
    mix: float = Field(default=.2, ge=0, le=.9)
    seed: int = Field(default=42, ge=0, le=2147483647)

    @model_validator(mode='after')
    def validate_settings(self):
        if self.method not in METHODS:
            raise ValueError('Unknown distillation method')
        if self.method != 'logit_kd' and self.max_new_tokens >= self.context:
            raise ValueError('Leave room for the prompt in the context')
        return self

    def local(self):
        paths = {k: Path(getattr(self, k)).expanduser().resolve() for k in ('student','teacher','dataset')}
        for k in ('student','teacher'):
            folder = paths[k]
            if not (folder/'config.json').is_file() or not any(folder.glob('*.safetensors')):
                raise ValueError(f'{k}: select a local Hugging Face model with safetensors weights')
        if paths['student'] == paths['teacher']:
            raise ValueError('Choose different student and teacher models')
        if not paths['dataset'].is_file():
            raise ValueError('Select a local JSONL file')
        return self.model_copy(update={k:str(v) for k,v in paths.items()})


def prepare(c):
    from transformers import AutoTokenizer, AutoConfig

    def tokenizer(path):
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if config.is_encoder_decoder or getattr(config, 'quantization_config', None):
            raise ValueError('Use unquantized causal language models')
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if not getattr(tok, 'backend_tokenizer', None):
            raise ValueError('A fast tokenizer is required for compatibility checks')
        if len(tok) > config.vocab_size or c.context > getattr(config,'max_position_embeddings',c.context):
            raise ValueError('Vocabulary or context exceeds model capacity')
        return tok

    student, teacher = tokenizer(c.student), tokenizer(c.teacher)
    def signature(tok):
        data = json.loads(tok.backend_tokenizer.to_str())
        return (tok.get_vocab(), tok.special_tokens_map,
                *(data.get(k) for k in ('normalizer','pre_tokenizer','post_processor','decoder','model','added_tokens')))
    if signature(student) != signature(teacher) or set(student.get_vocab().values()) != set(range(len(student))):
        raise ValueError('Incompatible tokenizers. Use identical token IDs, special tokens and tokenization rules')
    rows = []
    with open(c.dataset, encoding='utf-8-sig') as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                prompt = row['prompt']
                response = row.get('response') if c.method == 'logit_kd' else None
                if not isinstance(prompt,str) or not prompt.strip():
                    raise ValueError('Missing prompt')
                if c.method == 'logit_kd' and (not isinstance(response,str) or not response.strip()):
                    raise ValueError('Missing response')
                prefix = student.encode(prompt, add_special_tokens=False)
                target = student.encode(response, add_special_tokens=False) if response else []
                if not prefix or (response and not target) or len(prefix)+(len(target) or c.max_new_tokens) > c.context:
                    raise ValueError('Empty token sequence or context exceeded')
                rows.append((prefix,target))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f'JSONL line {i}: {exc}') from exc
    if not rows:
        raise ValueError('Empty dataset')
    return student, rows
