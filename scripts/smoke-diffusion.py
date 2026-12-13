"""Offline SD1.5 full/LoRA mechanics with a real tiny Diffusers pipeline.
Use the pretrained-image Python: MAH_DIFFUSION_PYTHON .../python scripts/smoke-diffusion.py
No production checkpoint is downloaded; this verifies training/export/reload, not image quality.
"""
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from transformers import CLIPTextConfig,CLIPTextModel,CLIPTokenizer
from backend.services.diffusion.runtime import prepare_diffusers
prepare_diffusers()
from diffusers import StableDiffusionPipeline,UNet2DConditionModel,AutoencoderKL,DDPMScheduler
from backend.services.diffusion.runtime import train,generate

torch.set_num_threads(2)
with tempfile.TemporaryDirectory(prefix='mah-sd15-smoke-') as temporary:
    root=Path(temporary);source=root/'pipeline';tokens=root/'tokens';tokens.mkdir()
    (tokens/'vocab.json').write_text(json.dumps({'<|startoftext|>':0,'<|endoftext|>':1,'a</w>':2,'r</w>':3,'e</w>':4,'d</w>':5}))
    (tokens/'merges.txt').write_text('#version: 0.2\n')
    tokenizer=CLIPTokenizer(str(tokens/'vocab.json'),str(tokens/'merges.txt'),model_max_length=16)
    text=CLIPTextModel(CLIPTextConfig(vocab_size=6,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=4,max_position_embeddings=16,bos_token_id=0,eos_token_id=1,pad_token_id=1))
    unet=UNet2DConditionModel(sample_size=16,in_channels=4,out_channels=4,layers_per_block=1,block_out_channels=(16,32),down_block_types=('DownBlock2D','CrossAttnDownBlock2D'),up_block_types=('CrossAttnUpBlock2D','UpBlock2D'),cross_attention_dim=16,attention_head_dim=4,norm_num_groups=8)
    vae=AutoencoderKL(in_channels=3,out_channels=3,down_block_types=('DownEncoderBlock2D','DownEncoderBlock2D'),up_block_types=('UpDecoderBlock2D','UpDecoderBlock2D'),block_out_channels=(16,32),layers_per_block=1,latent_channels=4,norm_num_groups=8,sample_size=32)
    # Synthetic fixture has no safety component; production loading retains the
    # safety configuration declared by each downloaded pipeline.
    pipe=StableDiffusionPipeline(vae=vae,text_encoder=text,tokenizer=tokenizer,unet=unet,scheduler=DDPMScheduler(),safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    pipe.save_pretrained(source,safe_serialization=True)
    Image.new('RGB',(32,32),'red').save(root/'red.png')
    data=root/'train.jsonl';data.write_text(json.dumps({'image':'red.png','caption':'a red square'})+'\n')
    for method in ['full','lora']:
        config=dict(model_id='sd15',operation='train',model_path=str(source),adapter_path='',dataset_path=str(data),device='cpu',seed=42,image_size=32,seq_len=64,batch_size=1,max_steps=2,save_every=1,learning_rate=.0001,tuning_method=method,resume_from_checkpoint='',output_dir=str(root/method),sampling_steps=2,guidance_scale=1.,cpu_offload=False,prompt='a red square',allow_model_code=False,max_new_tokens=8,temperature=0.)
        result=train(config,root/f'{method}.json')
        assert len(result['loss_history'])==2 and all(torch.isfinite(torch.tensor(result['loss_history'])))
        generated=generate({**config,'model_path':result['export_path'] if method=='full' else str(source),'adapter_path':result['export_path'] if method=='lora' else ''},root/f'generated-{method}')
        assert Image.open(generated['image_path']).size==(32,32)
        resumed=train({**config,'resume_from_checkpoint':str(root/method/'checkpoint-2'),'max_steps':3,'output_dir':str(root/f'{method}-resume')},root/f'{method}-resume.json')
        assert resumed['current_step']==3
        print(f'PASS SD1.5 {method}: finite real loss, export + pipeline/adapter reload, generation, optimizer resume',flush=True)
