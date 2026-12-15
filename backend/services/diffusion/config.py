from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import model_info


class DiffusionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    model_id:str='native_ddpm'
    operation:Literal['train','generate']='generate'
    native_size:Literal['nano','tiny','small']='tiny'
    noise_schedule:Literal['linear','cosine']='linear'
    model_path:str=Field(default='',max_length=2000)
    adapter_path:str=Field(default='',max_length=2000)
    dataset_path:str=Field(default='',max_length=2000)
    validation_path:str=Field(default='',max_length=2000)
    eval_every:int=Field(default=50,ge=1,le=100000)
    prompt:str=Field(default='',max_length=16000)
    device:Literal['auto','cpu','cuda']='auto'
    gpu_ids:list[int]=Field(default_factory=list,max_length=1)
    image_size:int=Field(default=32,ge=16,le=1024,multiple_of=8)
    seq_len:int=Field(default=128,ge=16,le=512)
    batch_size:int=Field(default=2,ge=1,le=32)
    max_steps:int=Field(default=100,ge=1,le=100000)
    save_every:int=Field(default=50,ge=1,le=100000)
    learning_rate:float=Field(default=.0001,gt=0,le=.01)
    tuning_method:Literal['full','lora']='full'
    sampling_steps:int=Field(default=20,ge=1,le=200)
    max_new_tokens:int=Field(default=32,ge=1,le=256)
    temperature:float=Field(default=0.,ge=0,le=2)
    guidance_scale:float=Field(default=7.5,ge=0,le=30)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    cpu_offload:bool=True
    allow_model_code:bool=False
    resume_from_checkpoint:str=Field(default='',max_length=2000)

    @model_validator(mode='after')
    def coherent(self):
        info=model_info(self.model_id)
        if self.operation=='train' and self.tuning_method not in info['methods']:raise ValueError('This model does not support the selected training method')
        if self.operation=='train' and self.validation_path and info['repo_id']:raise ValueError('Held-out validation is currently supported for native models only')
        if any(gpu<0 for gpu in self.gpu_ids):raise ValueError('GPU id must be nonnegative')
        if info['kind']=='image' and not info['repo_id'] and self.image_size>128:raise ValueError('Native image training supports image sizes up to 128')
        if info['kind']=='text' and self.max_new_tokens>=self.seq_len:raise ValueError('Generated tokens must leave room for the prompt')
        if self.operation=='generate' and info['repo_id'] and not self.prompt.strip():raise ValueError('A generation prompt is required')
        return self
