"""Real from-scratch CUDA validation; never loads pretrained weights.
python scripts/validate-diffusion-cuda.py --gpu 1 --output /tmp/diffusion-cuda.json
Uses only the selected GPU. Other processes and cached models are untouched.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=0);p.add_argument('--output',required=True);p.add_argument('--case',default='');p.add_argument('--long-text',action='store_true');p.add_argument('--stress-text',action='store_true');p.add_argument('--heldout',action='store_true');args=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image,ImageDraw
from safetensors.torch import load_file
from backend.routes.diffusion import DiffusionRequest
from backend.services.diffusion.models import create_native,schedule
from backend.services.diffusion.data import load_image,text_rows,text_batch
from backend.services.diffusion.runtime import train,generate
assert torch.cuda.is_available(),'A working CUDA GPU is required'
torch.use_deterministic_algorithms(True)
torch.set_num_threads(2)
network=[]
original=socket.socket.connect
def blocked(*a,**k):network.append(True);raise RuntimeError('Network disabled during from-scratch validation')
socket.socket.connect=blocked
results=[]
try:
 with tempfile.TemporaryDirectory(prefix='mah-3090-') as temporary:
  root=Path(temporary);data=root/'data';data.mkdir()
  for index in range(32):
   image=Image.new('RGB',(64,64),'white');x=2+(index%8)*6;y=4+(index//8)*10
   ImageDraw.Draw(image).rectangle((x,y,x+10,y+10),fill='red');image.save(data/f'{index}.png')
  images=data/'images.jsonl';images.write_text(''.join(json.dumps({'image':f'{index}.png'})+'\n' for index in range(24)))
  text=data/'text.jsonl';text.write_text(''.join(json.dumps({'prompt':'Color: ','response':'red'})+'\n' for _ in range(16)))
  cases=[('native_ddpm','nano',32,8,100),('native_unet','nano',32,8,150),('native_unet','tiny',64,4,100),('native_unet','small',128,2,20),('native_mdlm','nano',32,8,200),('native_mdlm','tiny',32,8,100),('native_mdlm','small',32,4,50)]
  for model_id,size,resolution,batch,steps in cases:
   name=f'{model_id}-{size}'
   if args.case and name!=args.case:continue
   gc.collect();torch.cuda.empty_cache()
   is_text=model_id=='native_mdlm'
   c=DiffusionRequest(model_id=model_id,native_size=size,noise_schedule='cosine' if model_id=='native_unet' else 'linear',operation='train',device='cuda',batch_size=batch,max_steps=steps,save_every=steps,learning_rate=.001 if not is_text else .002,image_size=resolution,seq_len=64,dataset_path=str(text if is_text else images),sampling_steps=30,max_new_tokens=32 if args.long_text and is_text else 4,prompt='Color: ').model_dump()
   if args.stress_text and is_text:
    long_data=data/'long.jsonl';long_data.write_text(json.dumps({'text':'abcde '*100})+'\n')
    c.update(seq_len=512,batch_size=16,max_steps=20,save_every=20,dataset_path=str(long_data))
    steps=20;batch=16
   if args.heldout:
    heldout=data/('heldout-text.jsonl' if is_text else 'heldout-images.jsonl')
    heldout.write_text(json.dumps({'prompt':'Unseen color: ','response':'red'})+'\n' if is_text else ''.join(json.dumps({'image':f'{index}.png'})+'\n' for index in range(24,32)))
    c.update(validation_path=str(heldout),eval_every=10)
   c['output_dir']=str(root/name)
   def evaluate(model):
    model.eval()
    with torch.no_grad():
     if is_text:
      ids,eligible,attention=text_batch(text_rows(c['dataset_path'],c['seq_len'])[:1],'cuda',259)
      logits=model(ids.masked_fill(eligible,258),attention_mask=attention).logits
      return float(torch.nn.functional.cross_entropy(logits[eligible],ids[eligible]))
     clean=torch.stack([load_image(data/f'{index}.png',resolution) for index in range(24,32)]).cuda()
     g=torch.Generator(device='cuda').manual_seed(1928);noise=torch.randn(clean.shape,device='cuda',generator=g)
     t=torch.tensor([50,150,350,650,50,150,350,650],device='cuda')
     _,alpha=schedule('cuda',c['noise_schedule']);a=alpha[t,None,None,None]
     return float(torch.nn.functional.mse_loss(model(a.sqrt()*clean+(1-a).sqrt()*noise,t),noise))
   torch.manual_seed(c['seed']);model=create_native(c).cuda();before=evaluate(model);del model
   gc.collect();torch.cuda.empty_cache()
   started=time.monotonic();trained=train(c,root/f'{name}.json');wall=time.monotonic()-started
   metrics=json.loads((root/f'{name}.json').read_text())
   model=create_native(c).cuda();model.load_state_dict(load_file(str(Path(trained['export_path'])/'model.safetensors')));after=evaluate(model);del model
   generated=generate({**c,'model_path':trained['export_path']},root/f'{name}-generated')
   assert after<before,(name,before,after)
   report=dict(model_id=model_id,size=size,parameters=metrics['parameters'],steps=steps,batch=batch,resolution=None if is_text else resolution,sequence_length=c['seq_len'] if is_text else None,actual_train_sequence_length=len(text_rows(c['dataset_path'],c['seq_len'])[0][0]) if is_text else None,
    wall_seconds=round(wall,3),steps_per_second=round(metrics['steps_per_second'],3),peak_allocated_gib=round(metrics['peak_allocated_gib'],4),peak_reserved_gib=round(metrics['peak_reserved_gib'],4),
    evaluation=('fully masked long synthetic text' if args.stress_text else 'fully masked repeated response (memorization check)') if is_text else 'fixed-noise denoising MSE on 8 held-out synthetic images',before=before,after=after,
    generation_passed=True,generated_text=generated.get('text'),resume_bitwise=None)
   if (model_id,size) in [('native_mdlm','nano'),('native_unet','nano')]:
    resumed={**c,'max_steps':steps+5,'output_dir':str(root/f'{name}-resumed'),'resume_from_checkpoint':str(Path(c['output_dir'])/f'checkpoint-{steps}')}
    resumed_result=train(resumed,root/f'{name}-resumed.json')
    baseline=train({**c,'max_steps':steps+5,'output_dir':str(root/f'{name}-baseline')},root/f'{name}-baseline.json')
    left=load_file(str(Path(resumed_result['export_path'])/'model.safetensors'));right=load_file(str(Path(baseline['export_path'])/'model.safetensors'))
    report['resume_bitwise']=all(torch.equal(left[key],right[key]) for key in left)
    assert report['resume_bitwise'],name
    del left,right
   if args.heldout:
    report['validation_history']=trained['validation_history']
    report['validation_examples']=metrics['validation_examples']
    report['validation_metric']=metrics['validation_metric']
    assert report['validation_history'] and all(__import__('math').isfinite(point['loss']) for point in report['validation_history'])
   results.append(report)
   print(json.dumps(report),flush=True)
  if not results:raise ValueError('No benchmark case matched --case')
  summary=dict(gpu=torch.cuda.get_device_name(0),physical_gpu_index=args.gpu,vram_total_gib=torch.cuda.get_device_properties(0).total_memory/2**30,torch=torch.__version__,network_attempts=len(network),pretrained_weights=False,results=results)
  Path(args.output).write_text(json.dumps(summary,indent=2)+'\n')
finally:socket.socket.connect=original
