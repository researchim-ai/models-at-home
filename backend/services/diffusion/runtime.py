"""Local workers with explicit exports and optimizer checkpoints."""
import hashlib
import json
import math
from pathlib import Path
import time
import tempfile
import shutil
import torch
import torch.nn.functional as F
from backend.paths import atomic_json
from . import transport
from backend.services.diffusion.catalog import model_info
from backend.services.diffusion.models import ImageDenoiser,MaskedTextModel,masked_loss,sample_text,sample_images,schedule,create_native
from backend.services.diffusion.data import image_rows,load_image,text_rows,text_batch


def device(c):
    if c['device']=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA is unavailable in the diffusion Python')
    return torch.device('cuda' if c['device']!='cpu' and torch.cuda.is_available() else 'cpu')


def local_source(c):
    if not c['model_path']:raise ValueError('Download weights first or select a local model/export directory')
    source=Path(c['model_path']).expanduser()
    if not source.is_dir():raise ValueError('Download weights first or select a local model/export directory')
    return str(source)


def load_text(c,dev):
    info=model_info(c['model_id'])
    if info['family']=='native_mdlm':return create_native(c),None,258,259
    if not c['allow_model_code']:raise ValueError('LLaDA needs explicit permission to execute the downloaded model code')
    from transformers import AutoTokenizer,AutoModel
    source=local_source(c)
    # These are LLaDA tokenizers. Preserve the upstream regex; Transformers
    # 4.57.3's local-export Mistral heuristic also fires on non-Mistral configs.
    tokenizer=AutoTokenizer.from_pretrained(source,trust_remote_code=True,local_files_only=True,fix_mistral_regex=False)
    model=AutoModel.from_pretrained(source,trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32 if dev.type=='cpu' else torch.bfloat16)
    mask_id=getattr(model.config,'mask_token_id',None) or info['mask_id']
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None or pad==mask_id:raise ValueError('Tokenizer requires a pad/EOS token distinct from the mask token')
    return model,tokenizer,mask_id,pad


def prepare_diffusers():
    # Workers use Torch SDPA. An unrelated installed xformers wheel must not
    # make pipeline imports fail (e.g. mismatched FlashAttention/CUDA wheels).
    import diffusers.utils.import_utils as imports
    imports._xformers_available=False


def load_pipeline(c,dev):
    prepare_diffusers()
    from diffusers import DiffusionPipeline
    source=local_source(c)
    pipe=DiffusionPipeline.from_pretrained(source,local_files_only=True,use_safetensors=True,
        torch_dtype=torch.float32 if dev.type=='cpu' else torch.bfloat16)
    return pipe


def export_config(c):
    folder = Path(c['model_path'])
    meta = folder / 'diffusion.json'
    if not meta.is_file() or not (folder / 'model.safetensors').is_file():
        raise ValueError('A complete trained native export is required for generation')
    saved = json.loads(meta.read_text())
    if saved.get('model_id') != c['model_id'] or saved.get('config', {}).get('model_id') != c['model_id']:
        raise ValueError('Export belongs to another diffusion architecture')
    return saved['config']


def load_export(c):
    from safetensors.torch import load_file
    config = export_config(c)
    model = create_native(config)
    model.load_state_dict(load_file(str(Path(c['model_path']) / 'model.safetensors')))
    return model, config


def validation_data(c, training):
    """Independent local split. Evaluate at most 64 examples in deterministic order."""
    if not c.get('validation_path'):return [],None
    if model_info(c['model_id'])['repo_id']:raise ValueError('Held-out validation is supported for native models only')
    images=model_info(c['model_id'])['kind']=='image'
    rows=image_rows(c['validation_path'],c['image_size']) if images else text_rows(c['validation_path'],c['seq_len'])
    def identity(row):
        if not images:return tuple(row[0])
        digest=hashlib.sha256()
        with open(row['image'],'rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
        return digest.hexdigest()
    train_ids={identity(row) for row in training}
    identities=[identity(row) for row in rows]
    if train_ids.intersection(identities):raise ValueError('Validation overlaps training data (identical image files or token sequences); use an independent split')
    fingerprint=hashlib.sha256(json.dumps([rows,identities],sort_keys=True).encode()).hexdigest()
    return rows[:64],fingerprint


@torch.inference_mode()
def evaluate_native(model,rows,c,dev):
    """Fixed-noise image MSE or fully masked target-token CE, never training loss."""
    images=model_info(c['model_id'])['kind']=='image'
    generator=torch.Generator(device=dev).manual_seed(c['seed'])
    was_training=model.training;model.eval();total=0.;count=0
    try:
        if images and c['model_id'] not in transport.METHODS:_,alpha=schedule(dev,c.get('noise_schedule','linear'))
        for start in range(0,len(rows),c['batch_size']):
            selected=rows[start:start+c['batch_size']]
            if images:
                clean=torch.stack([load_image(row['image'],c['image_size']) for row in selected]).to(dev)
                if c['model_id'] in transport.METHODS:
                    total += transport.loss(c['model_id'], model, clean, generator).item() * len(selected)
                    count += len(selected)
                    continue
                noise=torch.randn(clean.shape,device=dev,generator=generator)
                t=torch.randint(0,1000,(len(selected),),device=dev,generator=generator)
                a=alpha[t,None,None,None]
                prediction=model(a.sqrt()*clean+(1-a).sqrt()*noise,t)
                total+=F.mse_loss(prediction.float(),noise.float(),reduction='sum').item();count+=noise.numel()
            else:
                ids,eligible,attention=text_batch(selected,dev,259)
                logits=model(ids.masked_fill(eligible,258),attention_mask=attention).logits.float()
                total+=F.cross_entropy(logits[eligible],ids[eligible],reduction='sum').item();count+=int(eligible.sum())
        value=total/max(count,1)
        if not math.isfinite(value):raise ValueError('Non-finite validation loss')
        return value
    finally:model.train(was_training)


def validation_metric(info):
    if info['id'] in transport.METHODS:
        return transport.METHODS[info['id']][2]
    return 'fixed_noise_mse' if info['kind']=='image' else 'fully_masked_token_ce'


def probe(c):
    dev=device(c);info=model_info(c['model_id']);checks=[]
    if c['operation']=='train':
        if info['kind']=='image':
            rows=image_rows(c['dataset_path'],c['image_size'],bool(info['repo_id']))
        else:
            tokenizer=None
            if info['family']=='llada':
                if not c['allow_model_code']:raise ValueError('Enable model-code permission for LLaDA')
                from transformers import AutoTokenizer
                tokenizer=AutoTokenizer.from_pretrained(local_source(c),trust_remote_code=True,local_files_only=True,fix_mistral_regex=False)
            rows=text_rows(c['dataset_path'],c['seq_len'],tokenizer)
        validation,_=validation_data(c,rows)
        checks.append(f'{len(rows)} training examples validated')
        checks.append(f'{len(validation)} held-out examples; {validation_metric(info)}; first 64 at most' if validation else 'No held-out dataset selected; training loss alone does not measure generalization')
    else:
        if info['repo_id']:local_source(c)
        else:
            export_config(c)
    if info['repo_id']:
        source=Path(local_source(c))
        if c['adapter_path'] and not Path(c['adapter_path']).is_dir():raise ValueError('LoRA directory does not exist')
        if info['kind']=='image':
            index=source/'model_index.json'
            if not index.is_file():raise ValueError('Select a Diffusers pipeline directory containing model_index.json')
            expected={'sd15':'StableDiffusionPipeline','sdxl':'StableDiffusionXLPipeline','flux':'FluxPipeline'}[info['family']]
            if json.loads(index.read_text()).get('_class_name')!=expected:raise ValueError('Pipeline architecture does not match the selected model')
            prepare_diffusers()
            import diffusers
            from diffusers import DiffusionPipeline
            checks.append('Diffusers '+diffusers.__version__)
        else:
            config=source/'config.json'
            if not config.is_file() or json.loads(config.read_text()).get('model_type') not in ('llada','illada'):raise ValueError('Select a LLaDA/iLLaDA base model directory')
            import transformers
            if not c['allow_model_code']:raise ValueError('Enable model-code permission for LLaDA')
            checks.append('Transformers '+transformers.__version__)
    checks.append('Device: '+str(dev))
    return {'ready':True,'checks':checks}


def train(c,metrics):
    from safetensors.torch import save_file
    torch.set_num_threads(2);torch.manual_seed(c['seed'])
    dev=device(c);info=model_info(c['model_id']);family=info['family']
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True)
    pipe=None;tokenizer=None;mask_id=258;pad=259
    if info['kind']=='image' and not info['repo_id']:model=create_native(c);rows=image_rows(c['dataset_path'],c['image_size'])
    elif info['kind']=='text':
        model,tokenizer,mask_id,pad=load_text(c,dev);rows=text_rows(c['dataset_path'],c['seq_len'],tokenizer)
        if info['repo_id'] and c['tuning_method']=='lora':
            from peft import LoraConfig,get_peft_model
            model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules='all-linear',bias='none'))
    elif family=='sd15':
        pipe=load_pipeline(c,dev)
        if not all(hasattr(pipe,key) for key in ('unet','vae','text_encoder','tokenizer','scheduler')):raise ValueError('SD1.5 tuning requires a Stable Diffusion UNet pipeline')
        model=pipe.unet
        # Train in FP32; frozen encoders use the same dtype as the input tensors.
        model.float();pipe.vae.float().requires_grad_(False).eval().to(dev);pipe.text_encoder.float().requires_grad_(False).eval().to(dev)
        if c['tuning_method']=='lora':
            from peft import LoraConfig
            model.requires_grad_(False)
            model.add_adapter(LoraConfig(r=8,lora_alpha=16,target_modules=['to_q','to_k','to_v','to_out.0'],init_lora_weights='gaussian'))
        rows=image_rows(c['dataset_path'],c['image_size'],True)
    else:raise ValueError('Training is not implemented for this model')
    validation,validation_fingerprint=validation_data(c,rows)
    model.to(dev).train()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['learning_rate'])
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode())
    if info['kind']=='image':
        for row in rows:
            with open(row['image'],'rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    fingerprint=digest.hexdigest()
    start=0;losses=[];validation_history=[]
    if c['resume_from_checkpoint']:
        checkpoint=Path(c['resume_from_checkpoint'])
        saved=json.loads((checkpoint/'diffusion.json').read_text())
        if saved.get('validation_fingerprint')!=validation_fingerprint:raise ValueError('Resume validation dataset changed')
        if saved['fingerprint']!=fingerprint:raise ValueError('Resume dataset changed')
        for key in ('model_id','image_size','seq_len','batch_size','tuning_method','seed','learning_rate','model_path','native_size','noise_schedule'):
            if saved['config'].get(key,{'native_size':'tiny','noise_schedule':'linear'}.get(key))!=c.get(key,{'native_size':'tiny','noise_schedule':'linear'}.get(key)):raise ValueError('Resume setting changed: '+key)
        if c['tuning_method']=='lora':
            from safetensors.torch import load_file
            partial=load_file(str(checkpoint/'model.safetensors'))
            required={name for name,p in model.named_parameters() if p.requires_grad}
            if set(partial)!=required:raise ValueError('Adapter checkpoint parameter contract changed')
            model.load_state_dict(partial,strict=False)
        else:
            from safetensors.torch import load_model as restore
            restore(model,str(checkpoint/'model.safetensors'))
        state=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True)
        optimizer.load_state_dict(state['optimizer']);start=state['step'];losses=state['losses']
        validation_history=state.get('validation_history',[])
        torch.set_rng_state(state['rng'])
        if dev.type=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        if start>=c['max_steps']:raise ValueError('Resume max steps must exceed checkpoint step')
    if family=='native_ddpm':
        _,alpha=schedule(dev,c.get('noise_schedule','linear'))
    begin=time.monotonic()
    parameters=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    def save(destination,step):
        destination.parent.mkdir(parents=True,exist_ok=True)
        folder=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent))
        if c['tuning_method']=='lora':
            save_file({name:value.detach().cpu().contiguous() for name,value in model.named_parameters() if value.requires_grad},str(folder/'model.safetensors'))
        else:
            from safetensors.torch import save_model
            save_model(model,str(folder/'model.safetensors'))
        atomic_json(folder/'diffusion.json',dict(format='mah_diffusion_v1',model_id=c['model_id'],config=c,fingerprint=fingerprint,validation_fingerprint=validation_fingerprint,step=step))
        torch.save(dict(optimizer=optimizer.state_dict(),step=step,losses=losses,validation_history=validation_history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev.type=='cuda' else None),folder/'optimizer.pt')
        if destination.exists():
            shutil.rmtree(folder)
            raise ValueError('Checkpoint/export destination already exists')
        folder.rename(destination)
    for step in range(start,c['max_steps']):
        selected=[rows[(step*c['batch_size']+i)%len(rows)] for i in range(c['batch_size'])]
        optimizer.zero_grad(set_to_none=True)
        if info['kind']=='text':
            ids,eligible,attention=text_batch(selected,dev,pad)
            loss=masked_loss(model,ids,eligible,attention,mask_id)
        else:
            images=torch.stack([load_image(row['image'],c['image_size']) for row in selected]).to(dev)
            if family in transport.METHODS:
                loss=transport.loss(family,model,images)
            elif pipe:
                with torch.no_grad():
                    images=pipe.vae.encode(images).latent_dist.sample()*pipe.vae.config.scaling_factor
                    tokens=pipe.tokenizer([r['caption'] for r in selected],padding='max_length',max_length=pipe.tokenizer.model_max_length,truncation=True,return_tensors='pt').input_ids.to(dev)
                    encoded=pipe.text_encoder(tokens)[0]
                noise=torch.randn_like(images);t=torch.randint(0,pipe.scheduler.config.num_train_timesteps,(len(selected),),device=dev)
                noisy=pipe.scheduler.add_noise(images,noise,t)
                prediction=model(noisy,t,encoder_hidden_states=encoded).sample
                prediction_type=pipe.scheduler.config.prediction_type
                target=noise if prediction_type=='epsilon' else pipe.scheduler.get_velocity(images,noise,t) if prediction_type=='v_prediction' else None
                if target is None:raise ValueError('Unsupported diffusion prediction type')
            else:
                noise=torch.randn_like(images);t=torch.randint(0,1000,(len(selected),),device=dev)
                a=alpha[t,None,None,None];noisy=a.sqrt()*images+(1-a).sqrt()*noise
                prediction=model(noisy,t);target=noise
            if family not in transport.METHODS:
                loss=F.mse_loss(prediction.float(),target.float())
        if not torch.isfinite(loss):raise ValueError('Non-finite diffusion loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):raise ValueError('Non-finite diffusion gradients')
        optimizer.step();losses.append(float(loss.detach()))
        current=step+1
        if validation and (current%c.get('eval_every',50)==0 or current==c['max_steps']):
            validation_history.append(dict(step=current,loss=evaluate_native(model,validation,c,dev)))
        if dev.type=='cuda':torch.cuda.synchronize(dev)
        elapsed=time.monotonic()-begin
        atomic_json(metrics,dict(status='running',stage='diffusion',current_step=current,total_steps=c['max_steps'],loss_history=losses,
            current_loss=losses[-1],validation_history=validation_history,validation_examples=len(validation),
            validation_metric=validation_metric(info) if validation else None,elapsed_seconds=elapsed,parameters=parameters,trainable_parameters=trainable,device=str(dev),
            gpu_name=torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,
            peak_allocated_gib=torch.cuda.max_memory_allocated(dev)/2**30 if dev.type=='cuda' else 0.,
            peak_reserved_gib=torch.cuda.max_memory_reserved(dev)/2**30 if dev.type=='cuda' else 0.,
            steps_per_second=(current-start)/elapsed,eta_seconds=elapsed/(current-start)*(c['max_steps']-current)))
        if current%c['save_every']==0:save(output/f'checkpoint-{current}',current)
    final=output/'final_model';save(final,c['max_steps'])
    if pipe:
        if c['tuning_method']=='lora':
            from peft.utils import get_peft_model_state_dict
            from diffusers.utils import convert_state_dict_to_diffusers
            pipe.save_lora_weights(str(final),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(model)))
        else:pipe.save_pretrained(str(final),safe_serialization=True)
    elif info['repo_id']:
        model.save_pretrained(str(final),safe_serialization=True);tokenizer.save_pretrained(str(final))
    return dict(export_path=str(final),loss_history=losses,validation_history=validation_history,current_step=c['max_steps'])


def local_lora_weight_name(directory):
    """Avoid Diffusers' Hub filename guessing, which rejects even local offline loads."""
    root=Path(directory)
    if not root.is_dir():raise ValueError('LoRA directory does not exist')
    for name in ('pytorch_lora_weights.safetensors','adapter_model.safetensors'):
        if (root/name).is_file():return name
    files=sorted(root.glob('*.safetensors'))
    if len(files)==1:return files[0].name
    if not files:raise ValueError('LoRA directory must contain safetensors weights')
    raise ValueError('Multiple LoRA files found; use a directory with one adapter or pytorch_lora_weights.safetensors')


def generate(c,output):
    torch.set_num_threads(2);torch.manual_seed(c['seed'])
    c={**c,'operation':'generate'}
    dev=device(c);info=model_info(c['model_id']);folder=Path(output);folder.mkdir(parents=True,exist_ok=True)
    if info['kind']=='text':
        if not info['repo_id']:
            model, _ = load_export(c)
            tokenizer=None;mask_id=258;pad=259
        else:model,tokenizer,mask_id,pad=load_text(c,dev)
        if c['adapter_path']:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,c['adapter_path'],local_files_only=True)
        model.to(dev).eval()
        if tokenizer:
            prompt=tokenizer.apply_chat_template([{'role':'user','content':c['prompt']}],tokenize=False,add_generation_prompt=True) if tokenizer.chat_template else c['prompt']
            tokens=tokenizer.encode(prompt,add_special_tokens=False)
        else:tokens=[256]+list(c['prompt'].encode('utf-8'))
        if len(tokens)+c['max_new_tokens']>c['seq_len']:raise ValueError('Prompt + generated tokens exceed sequence length')
        ids=torch.tensor([tokens],device=dev)
        result=sample_text(model,ids,c['max_new_tokens'],min(c['sampling_steps'],c['max_new_tokens']),mask_id,c['temperature'],() if tokenizer else (256,259))
        decoded=result[0].tolist()
        eos=tokenizer.eos_token_id if tokenizer else 257
        if eos is not None and eos in decoded:decoded=decoded[:decoded.index(eos)]
        text=tokenizer.decode(decoded,skip_special_tokens=True) if tokenizer else bytes(t for t in decoded if t<256).decode('utf-8',errors='replace')
        return dict(text=text,tokens=result[0].tolist(),seed=c['seed'])
    if not info['repo_id']:
        model, trained = load_export(c)
        model.to(dev)
        model.eval()
        args = (model, trained['image_size'], c['sampling_steps'], dev, torch.Generator(device=dev).manual_seed(c['seed']))
        if info['family'] in transport.METHODS:
            images = transport.sample(info['family'], *args)
        else:
            images = sample_images(*args, trained.get('noise_schedule','linear'))
        from PIL import Image
        image=Image.fromarray(((images[0].permute(1,2,0).cpu().numpy()+1)*127.5).astype('uint8'))
    else:
        pipe=load_pipeline(c,dev)
        if c['adapter_path']:pipe.load_lora_weights(c['adapter_path'],weight_name=local_lora_weight_name(c['adapter_path']),local_files_only=True,use_safetensors=True)
        if c['cpu_offload'] and dev.type=='cuda':pipe.enable_model_cpu_offload()
        else:pipe.to(dev)
        if hasattr(pipe,'enable_attention_slicing'):pipe.enable_attention_slicing()
        kwargs=dict(prompt=c['prompt'],height=c['image_size'],width=c['image_size'],num_inference_steps=c['sampling_steps'],guidance_scale=c['guidance_scale'],generator=torch.Generator(device=dev).manual_seed(c['seed']))
        if info['family']=='flux':kwargs['max_sequence_length']=256
        result=pipe(**kwargs);image=result.images[0]
        if image is None:raise ValueError('Pipeline did not return an image')
    image.save(folder/'generated.png')
    return dict(image_path=str(folder/'generated.png'),seed=c['seed'])
