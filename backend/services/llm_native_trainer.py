"""Text transport over Studio's native policy objectives and update loop.

Unsloth supplies model kernels only. No TRL trainer or loss is used here.
Checkpoints are committed at optimizer boundaries and retain pending rollouts.
"""
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random

from backend.services.datasets.text import load_records
from backend.services.trainers.update import PolicyUpdate

ENGINE = 'homellm_text_native_v1'


def complete_checkpoint(path):
    path=Path(path)
    if path.name.endswith('.incomplete'):return False
    try:
        manifest=json.loads((path/'native_manifest.json').read_text())
        if not isinstance(manifest,dict) or not isinstance(manifest.get('files'),dict): return False
        files=manifest['files']
        if not any(name.endswith('.safetensors') for name in files) or not any(name in files for name in ('config.json','adapter_config.json')):return False
        return (manifest.get('engine')==ENGINE and manifest.get('step',0)>0 and
                all(Path(name).name==name and isinstance(size,int) and size>0 and (path/name).is_file() and (path/name).stat().st_size==size
                    for name,size in manifest['files'].items()) and
                'native_state.pt' in manifest['files'])
    except (OSError,ValueError,TypeError,KeyError): return False


class NativeLLMTrainer(PolicyUpdate):
    def __init__(self,config,metrics):
        import torch
        import numpy as np
        from homellm.training.rl.experience import ReplayBuffer
        from backend.services.posttraining import objective
        self.objective = objective(config["grpo_algorithm"])
        from backend.services.rewards.text import build_reward
        from backend.services.trainers.policy import native_config
        self.config,self.metrics,self.torch=config,metrics,torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        if config.get('gpu_ids') and self.device!='cuda':raise ValueError('CUDA is unavailable for the selected GPU in this ML runtime')
        self.seed=int(config.get('seed',42))
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(self.seed)
        self.rl=native_config(config)
        self.data=load_records(config['data_path'])
        self.order=list(range(len(self.data)));random.shuffle(self.order)
        self.reward=build_reward(config)
        self.metrics.update(status='loading_model',stage='grpo',rl_engine=ENGINE,native_algorithm=self.objective.id)
        self.model,self.tokenizer=self._load_policy(config)
        if config['mixed_precision']=='fp16' and self.device=='cuda':
            for parameter in self.model.parameters():
                if parameter.requires_grad: parameter.data=parameter.data.float()
        for module in self.model.modules():
            if isinstance(module,torch.nn.Dropout): module.p=0.
        self.reference=None
        if self.rl.kl_weight>0 and not hasattr(self.model,'disable_adapter'):
            self.reference,_=self._load_policy({**config,'tuning_method':'full'},reference=True)
            self.reference.requires_grad_(False).eval()
        self.loss_fn=self.objective.loss(self.model,self.rl)
        self.buffer=ReplayBuffer();self.pending=[];self.sidecars={};self.successful={}
        self.cursor=self.step=self.filtered=self.generated=self.teacher_forwards=0
        optimizer=config['optimizer']
        if optimizer=='adamw_8bit':
            if self.device!='cuda': raise ValueError('AdamW8bit requires CUDA')
            from bitsandbytes.optim import AdamW8bit
            optimizer_class=AdamW8bit
        else: optimizer_class=torch.optim.AdamW
        self.optimizer=optimizer_class([p for p in self.model.parameters() if p.requires_grad],
            lr=config['learning_rate'],betas=tuple(config['betas']),eps=config['eps'],weight_decay=config['weight_decay'])
        self.scheduler_horizon=config['max_steps']
        self.scheduler=self._make_scheduler(self.scheduler_horizon)
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.device=='cuda' and config['mixed_precision']=='fp16')
        self.signature=self._signature()
        self._restore()
        self._training_mode()
        metrics.update(native_loss_class=type(self.loss_fn).__module__+'.'+type(self.loss_fn).__name__,
            trainable_params=sum(p.numel() for p in self.model.parameters() if p.requires_grad),dropout_disabled=True)

    def _make_scheduler(self,horizon):
        from transformers import get_scheduler
        scheduler=get_scheduler(self.config['lr_schedule'],self.optimizer,
            num_warmup_steps=self.config['warmup_steps'],num_training_steps=horizon)
        # Preserve an exhausted horizon without cycling cosine LR back upward.
        scheduler.lr_lambdas=[lambda step,fn=fn:fn(min(step,horizon)) for fn in scheduler.lr_lambdas]
        floor=float(self.config.get('min_lr_ratio',0));warmup=self.config['warmup_steps']
        if floor>0:
            scheduler.lr_lambdas=[lambda step,fn=fn:fn(step) if step<warmup else floor+(1-floor)*fn(step)
                                  for fn in scheduler.lr_lambdas]
        return scheduler

    def _load_policy(self,config,reference=False):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
        source=config['base_model_path']
        dtype=torch.float32 if self.device=='cpu' or config['mixed_precision']=='no' else (
            torch.float16 if config['mixed_precision']=='fp16' else torch.bfloat16)
        if self.device=='cuda' and dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError('This GPU does not support BF16; select FP16 or Float32')
        method=config['tuning_method']
        if config['training_backend']=='unsloth':
            if self.device!='cuda': raise ValueError('Unsloth requires a CUDA GPU')
            from unsloth import FastLanguageModel
            model,tokenizer=FastLanguageModel.from_pretrained(model_name=source,max_seq_length=config['seq_len'],
                dtype=dtype,load_in_4bit=method=='qlora',full_finetuning=method=='full',fast_inference=False)
            if method!='full' and not reference:
                model=FastLanguageModel.get_peft_model(model,r=config['lora_r'],lora_alpha=config['lora_alpha'],
                    lora_dropout=0.,target_modules=config.get('lora_target_modules') or 'all-linear',bias='none',
                    use_gradient_checkpointing=False,random_state=self.seed)
        else:
            tokenizer=AutoTokenizer.from_pretrained(source,trust_remote_code=True)
            from backend.services.accelerators.attention import resolve_attention
            attention=resolve_attention(config,self.device) if dtype!=torch.float32 else 'sdpa'
            kwargs={'torch_dtype':dtype,'trust_remote_code':True,'attn_implementation':attention}
            if self.device=='cuda':kwargs['device_map']={'':0}
            if method=='qlora':
                if self.device!='cuda':raise ValueError('QLoRA requires CUDA')
                kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                    bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
            local=Path(source)/'config.json'
            kind=json.loads(local.read_text()).get('model_type') if local.is_file() else None
            if kind in ('homellm','homellm_moe','gpt2_home'):
                from backend.services.custom_models import model_classes
                _,model_class=model_classes({'homellm':'home','homellm_moe':'home_moe','gpt2_home':'gpt2'}[kind])
                kwargs.pop('attn_implementation',None)
            else:model_class=AutoModelForCausalLM
            model=model_class.from_pretrained(source,**kwargs)
            if self.device=='cpu':model=model.to('cpu')
            if method!='full' and not reference:
                from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
                if method=='qlora':model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
                model=get_peft_model(model,LoraConfig(r=config['lora_r'],lora_alpha=config['lora_alpha'],
                    lora_dropout=0.,target_modules=config.get('lora_target_modules') or 'all-linear',bias='none',task_type='CAUSAL_LM'))
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        if tokenizer.pad_token_id is None:raise ValueError('Tokenizer requires PAD or EOS token')
        if reference:model.requires_grad_(False).eval()
        return model,tokenizer

    def _training_mode(self):
        if self.config['training_backend']=='unsloth':
            from unsloth import FastLanguageModel
            FastLanguageModel.for_training(self.model,use_gradient_checkpointing=False)
        if self.config.get('grad_checkpoint'):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.train();self.model.config.use_cache=False

    def _amp(self):
        return super()._amp() if self.device=='cuda' else nullcontext()

    def _encode(self,messages,images=None):
        if self.tokenizer.chat_template:
            text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        else:text='\n'.join(message['content'] for message in messages)
        inputs=self.tokenizer(text,return_tensors='pt',return_token_type_ids=False)
        capacity=getattr(self.model.config,'max_position_embeddings',None) or getattr(self.model.config,'n_positions',None)
        limit=min(self.config['seq_len'],capacity) if isinstance(capacity,int) else self.config['seq_len']
        if inputs['input_ids'].shape[1]+self.rl.max_new_tokens>limit:
            raise ValueError('GRPO prompt + completion budget exceeds the model/context length')
        return inputs.to(self.model.device)

    def _collect(self):
        from homellm.training.rl.experience import Experience
        from homellm.training.rl.loss import compute_overlong_penalty
        from backend.services.trainers.policy import sequence_inputs
        torch=self.torch
        index=self.order[self.cursor%len(self.order)];self.cursor+=1
        example=self.data[index];prompt=example['messages'];answer=example['answer']
        inputs=self._encode(prompt);length=inputs['input_ids'].shape[1]
        self.model.eval()
        if self.config['training_backend']=='unsloth':
            from unsloth import FastLanguageModel
            FastLanguageModel.for_inference(self.model)
        with torch.no_grad(),self._amp():
            sequences=self.model.generate(**inputs,max_new_tokens=self.rl.max_new_tokens,do_sample=True,
                temperature=self.rl.temperature,top_p=1.,top_k=0,num_return_sequences=self.rl.group_size,
                pad_token_id=self.tokenizer.pad_token_id,use_cache=True)
        self._training_mode();self.model.eval()
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos])
        completions=[]
        for sequence in sequences:
            value=sequence[length:]
            for position,token in enumerate(value.tolist()):
                if token in eos:value=value[:position+1];break
            if not value.numel():raise ValueError('Completion has no policy actions')
            completions.append(value)
        texts=self.tokenizer.batch_decode(completions,skip_special_tokens=True)
        rewards=self.reward.batch_call(texts,[answer]*len(texts),prompt=prompt[-1]['content'],metadata=example['metadata']).to(self.model.device)
        if not torch.isfinite(rewards).all():raise ValueError('Reward is not finite')
        if self.rl.algorithm.value=='dapo':
            rewards+=compute_overlong_penalty(torch.tensor([len(c) for c in completions],device=rewards.device),
                self.rl.max_new_tokens,self.rl.overlong_buffer,self.rl.overlong_penalty)
        advantages=self.objective.advantages(rewards, self.rl)
        if self.rl.algorithm.value=='sdpo':
            candidates=[(float(r),text) for r,text in zip(rewards,texts) if r>=self.rl.sdpo_success_threshold]
            if candidates:self.successful[index]=max(candidates,key=lambda item:item[0])[1]
        uid=self.generated;items=[]
        for completion,text,reward,advantage in zip(completions,texts,rewards,advantages):
            sequence=torch.cat([inputs['input_ids'][0],completion]).unsqueeze(0)
            full=sequence_inputs(inputs,sequence)
            with torch.no_grad():
                old=self._log_probs(self.model,full,len(completion));ref=self._reference_log_probs(full,len(completion))
            items.append(Experience(sequences=sequence[0].cpu(),prompt_length=length,action_log_probs=old[0].cpu(),
                log_probs_ref=ref[0].cpu() if ref is not None else None,returns=reward.detach().cpu().view(1),
                advantages=advantage.detach().cpu().view(1),action_mask=torch.ones(len(completion)),
                attention_mask=torch.ones(sequence.shape[1]),prompt_id=uid,completion_text=text))
            self.metrics.log_sample_output(prompt[-1]['content'],text,float(reward))
        self._event('samples.jsonl',{'step':self.step,'prompt':prompt[-1]['content'],
            'reference_answer':answer,'completions':texts,'rewards':rewards.detach().cpu().tolist(),'engine':ENGINE})
        self.generated+=1
        added=self.buffer.append_group(items,uid,filter_zero_gradient=self.rl.dynamic_sampling)
        if added:self.sidecars[uid]={'inputs':{k:v.cpu() for k,v in inputs.items()},'index':index,'prompt':prompt,'reward_std':float(rewards.std())}
        else:self.filtered+=1
        return added,rewards.detach().cpu()

    def _teacher(self,experience,completion):
        from backend.services.trainers.policy import teacher_messages,sequence_inputs
        sidecar=self.sidecars[experience.prompt_id];solution=self.successful.get(sidecar['index'])
        if solution is None:return None
        inputs=self._encode(teacher_messages(sidecar['prompt'],solution))
        sequence=self.torch.cat([inputs['input_ids'],completion],dim=-1)
        self.teacher_forwards+=1
        with self.torch.no_grad():return self._log_probs(self.model,sequence_inputs(inputs,sequence),completion.shape[1]).detach()

    def _signature(self):
        excluded={'run_id','started_at','ui_run_dir','output_dir','experiment_name','resume_from_checkpoint',
            'resumed_from_run','max_steps','grpo_max_steps','grpo_max_optim_steps','grpo_max_prompts',
            'save_every','log_every','model_path','dataset_path','gpu_ids','scheduler_resync_on_resume'}
        # Fingerprint execution settings, data and local tokenizer/model files.
        payload={k:v for k,v in self.config.items() if k not in excluded}
        for key,value in list(payload.items()):
            if isinstance(value,(int,float)) and not isinstance(value,bool):payload[key]=float(value)
        from backend.services.rewards.registry import fingerprint
        fingerprint(self.config, payload)
        policy = getattr(self, 'objective', None)
        if policy and policy.native_only:
            payload['objective_version'] = policy.version
        digest = hashlib.sha256()
        with Path(self.config['data_path']).open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024*1024),b''):digest.update(chunk)
        payload['dataset_sha256']=digest.hexdigest()
        source=Path(self.config['base_model_path']);files={}
        if source.is_dir():
            for path in sorted(source.iterdir()):
                if path.is_file() and (path.suffix in ('.json','.safetensors','.bin','.model','.txt','.py','.tiktoken')):
                    digest=hashlib.sha256()
                    with path.open('rb') as handle:
                        for chunk in iter(lambda:handle.read(8*1024*1024),b''):digest.update(chunk)
                    files[path.name]=digest.hexdigest()
        from importlib.metadata import version,PackageNotFoundError
        packages=['torch','transformers','peft']+(['unsloth'] if self.config['training_backend']=='unsloth' else [])
        versions={}
        for name in packages:
            try:versions[name]=version(name)
            except PackageNotFoundError:versions[name]=None
        payload['runtime_versions']=versions
        payload['device_type']=self.device
        payload['base_files']=files
        payload['model_revision']=getattr(self.model.config,'_commit_hash',None)
        self.signature_payload=payload
        return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

    def _save(self,directory,*,state):
        import os
        import numpy as np
        directory=Path(directory);temporary=directory.with_name(directory.name+'.incomplete')
        temporary.mkdir(parents=True,exist_ok=False)
        if state or not self.config.get('merge_lora') or not hasattr(self.model,'peft_config') or self.config['tuning_method']=='qlora':
            self.model.save_pretrained(temporary)
        else:
            from homellm.models.adapters import merged_lora_cpu_state
            from safetensors.torch import save_file
            save_file(merged_lora_cpu_state(self.model),str(temporary/'model.safetensors'),metadata={'format':'pt'})
            self.model.config.save_pretrained(temporary)
            if getattr(self.model,'generation_config',None) is not None:self.model.generation_config.save_pretrained(temporary)
        self.tokenizer.save_pretrained(temporary)
        if state:
            self.torch.save({'engine':ENGINE,'signature':self.signature,'signature_payload':self.signature_payload,
                'step':self.step,'cursor':self.cursor,'order':self.order,'pending':self.pending,'sidecars':self.sidecars,
                'successful':self.successful,'filtered':self.filtered,'generated':self.generated,
                'teacher_forwards':self.teacher_forwards,'optimizer':self.optimizer.state_dict(),
                'scheduler':self.scheduler.state_dict(),'scaler':self.scaler.state_dict(),
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':self.torch.get_rng_state(),
                'cuda_rng':self.torch.cuda.get_rng_state_all() if self.torch.cuda.is_available() else None,
                'planned_max_steps':self.config['max_steps'],'scheduler_horizon':self.scheduler_horizon},temporary/'native_state.pt')
            files={p.name:p.stat().st_size for p in temporary.iterdir() if p.is_file()}
            (temporary/'native_manifest.json').write_text(json.dumps({'engine':ENGINE,'step':self.step,'files':files,'signature':self.signature,'cursor':self.cursor,'pending_completions':len(self.pending)}))
        os.replace(temporary,directory)
        self.metrics.log_checkpoint(str(directory),step=self.step)

    def _restore(self):
        import numpy as np
        checkpoint=self.config.get('resume_from_checkpoint')
        if not checkpoint:return
        if not complete_checkpoint(checkpoint):raise ValueError('Not a complete native LLM GRPO checkpoint; legacy/TRL optimizer checkpoints are incompatible')
        checkpoint=Path(checkpoint)
        state=self.torch.load(checkpoint/'native_state.pt',map_location='cpu',weights_only=False)
        if state.get('engine')!=ENGINE or state['signature']!=self.signature:
            differences={key:(value,self.signature_payload.get(key)) for key,value in state.get('signature_payload',{}).items() if value!=self.signature_payload.get(key)}
            raise ValueError(f'Native LLM GRPO checkpoint settings/model/data differ: {differences}')
        if hasattr(self.model,'peft_config'):
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights
            result=set_peft_model_state_dict(self.model,load_peft_weights(str(checkpoint)))
            missing=[key for key in result.missing_keys if 'lora_' in key or 'modules_to_save' in key]
            if result.unexpected_keys or missing:raise ValueError(f'Adapter checkpoint keys differ: missing={missing}, unexpected={result.unexpected_keys}')
        else:
            from safetensors.torch import load_file
            weights={}
            for path in checkpoint.glob('*.safetensors'):weights.update(load_file(str(path)))
            from backend.services.native_checkpoints import load_full_state
            load_full_state(self.model,weights)
        self.optimizer.load_state_dict(state['optimizer'])
        resync=self.config.get('scheduler_resync_on_resume',True)
        self.scheduler_horizon=self.config['max_steps'] if resync else state.get('scheduler_horizon',state['planned_max_steps'])
        self.scheduler=self._make_scheduler(self.scheduler_horizon)
        self.scheduler.load_state_dict(state['scheduler'])
        for group,base,fn in zip(self.optimizer.param_groups,self.scheduler.base_lrs,self.scheduler.lr_lambdas):group['lr']=base*fn(state['step'])
        self.scaler.load_state_dict(state['scaler'])
        self.step,self.cursor=state['step'],state['cursor']
        if self.step>=self.config['max_steps']:raise ValueError('Checkpoint reached max_steps; choose a larger plan')
        self.order,self.pending,self.sidecars=state['order'],state['pending'],state['sidecars']
        self.successful=state['successful'];self.filtered,self.generated=state['filtered'],state['generated']
        self.teacher_forwards=state.get('teacher_forwards',0)
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);self.torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None:
            if not self.torch.cuda.is_available():raise ValueError('CUDA checkpoint requires a CUDA runtime')
            self.torch.cuda.set_rng_state_all(state['cuda_rng'])
        self.metrics.update(resumed_step=self.step,resume_plan_changed=state['planned_max_steps']!=self.config['max_steps'])

    def _event(self,name,event):
        directory=Path(self.config['ui_run_dir']);directory.mkdir(parents=True,exist_ok=True)
        with (directory/name).open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')

    def train(self):
        from homellm.training.vlm_common import mark_training_completed
        initial_step=self.step
        target=self.config['max_steps'];needed=self.config['grpo_train_batch_size']*self.config['gradient_accumulation']
        self.metrics.update(status='training',total_steps=target,current_step=self.step)
        while self.step<target:
            if len(self.pending)<needed:
                self.buffer.clear();accepted=attempts=0
                groups=self.config['grpo_prompt_batch_size']
                while accepted<groups and attempts<groups*(1+self.rl.max_refill_rounds) and self.cursor<self.config['grpo_max_prompts']:
                    added,_=self._collect();accepted+=int(added);attempts+=1
                self.pending.extend(self.buffer.items)
                if accepted<groups and self.cursor<self.config['grpo_max_prompts']:
                    raise ValueError('Dynamic sampling exhausted refill rounds; revise reward or dataset')
            if not self.pending:
                if self.step==initial_step:raise ValueError('Prompt budget exhausted without a new optimizer update; increase max_prompts')
                self.metrics.update(stop_reason='max_prompts');break
            selected,self.pending=self.pending[:needed],self.pending[needed:]
            self.buffer.items=selected
            loss,kl,norm,distill=self._update();self.step+=1
            rewards=self.torch.stack([item.returns for item in selected]).flatten()
            groups={item.prompt_id for item in selected}
            std=sum(self.sidecars[uid]['reward_std'] for uid in groups)/len(groups)
            self.metrics.log_step(self.step,loss,self.optimizer.param_groups[0]['lr'],reward=float(rewards.mean()))
            for key,value in [('grad_norm_history',norm),('kl_history',kl),('reward_std_history',std),('sdpo_distill_history',distill)]:
                self.metrics.metrics.setdefault(key,[]).append(value)
            self.metrics.update(training_warning='Rewards are constant within groups; the reward advantage is zero.' if std==0 else None,
                current_kl=kl,grad_norm=norm,reward_std=std,generated_groups=self.generated,filtered_groups=self.filtered,
                data_cursor=self.cursor,pending_completions=len(self.pending),optimizer_step=self.step,
                actual_update_completions=len(selected),sdpo_teacher_forwards=self.teacher_forwards)
            self._event('metrics.jsonl',{'engine':ENGINE,'step':self.step,'current_step':self.step,
                'optim_step':self.step,'total_steps':target,'loss':loss,'reward':float(rewards.mean()),
                'grad_norm':norm,'kl':kl,'learning_rate':self.optimizer.param_groups[0]['lr']})
            live={item.prompt_id for item in self.pending}
            self.sidecars={key:value for key,value in self.sidecars.items() if key in live}
            if self.step%self.config['save_every']==0:self._save(Path(self.config['output_dir'])/f'checkpoint-{self.step}',state=True)
        final=Path(self.config['output_dir'])/'final_model';self._save(final,state=False)
        mark_training_completed(self.metrics,str(final))
