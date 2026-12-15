"""One-device causal LM sampler and STaR refitting from the original base."""
import json


def inspect_model(c):
    import torch
    import psutil
    from transformers import AutoConfig, AutoTokenizer
    from backend.services.weight_headers import elements

    device = torch.device('cpu' if c.device=='cpu' else f'cuda:{c.gpu}')
    if c.device=='cuda':
        if c.gpu>=torch.cuda.device_count():
            raise ValueError(f'CUDA device {c.gpu} is unavailable')
        torch.cuda.set_device(device)
    dtype = torch.bfloat16 if c.device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    opts = dict(local_files_only=True,trust_remote_code=False)
    config = AutoConfig.from_pretrained(c.model,**opts)
    if config.is_encoder_decoder or getattr(config,'quantization_config',None):
        raise ValueError('Choose an unquantized causal language model')
    tok = AutoTokenizer.from_pretrained(c.model,**opts)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError('Choose a chat model with a template and EOS token')
    size = elements(c.model)*torch.empty((),dtype=dtype).element_size()
    free = torch.cuda.mem_get_info()[0] if c.device=='cuda' else psutil.virtual_memory().available
    if size>free:
        raise ValueError(f'Weights alone require {size/2**30:.2f} GiB, available {free/2**30:.2f} GiB')
    return device,dtype,tok,dict(base_gib=round(size/2**30,2),free_gib=round(free/2**30,2))


class Generator:
    def __init__(self,c):
        import torch
        from transformers import AutoModelForCausalLM
        self.c = c
        self.device,dtype,self.tok,_ = inspect_model(c)
        torch.manual_seed(c.seed)
        opts = dict(local_files_only=True,trust_remote_code=False)
        self.base = AutoModelForCausalLM.from_pretrained(c.model,**opts,use_safetensors=True,dtype=dtype)
        self.base.to(self.device).requires_grad_(False).eval()
        self.model = self.base
        self.context = min(getattr(self.base.config,'max_position_embeddings',8192),8192)

    def encode(self, prompt):
        chat = [dict(role='user',content=prompt)]
        return self.tok.apply_chat_template(chat,add_generation_prompt=True,tokenize=True,return_dict=False)

    def generate(self,prompt,hint=None):
        import torch
        if self.c.method=='star':
            prompt += '\nExplain your solution briefly. End with a separate line: FINAL: <answer>'
            if hint is not None:
                prompt += '\nPRIVATE_HINT: '+hint+'\nSolve independently. Do not mention the hint.'
        ids = self.encode(prompt)
        if len(ids)+self.c.max_tokens>self.context:
            raise ValueError('Prompt plus generation exceeds the context limit')
        x = torch.tensor([ids],device=self.device)
        with torch.inference_mode():
            for _ in range(self.c.n):
                output = self.model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=True,
                    temperature=self.c.temperature,max_new_tokens=self.c.max_tokens,pad_token_id=self.tok.eos_token_id,
                    num_beams=1,num_return_sequences=1,use_cache=True)
                yield self.tok.decode(output[0,len(ids):],skip_special_tokens=True)

    def fit(self,dataset,output):
        import torch
        from peft import get_peft_model,LoraConfig
        if self.model is not self.base:
            self.base = self.model.unload()
        self.model = get_peft_model(self.base,LoraConfig(task_type='CAUSAL_LM',target_modules='all-linear',
                                                         r=8,lora_alpha=16,lora_dropout=0.))
        self.model.train()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable,lr=self.c.learning_rate,weight_decay=0.)
        losses = []
        with dataset.open(encoding='utf-8') as file:
            for line in file:
                chat = json.loads(line)['messages']
                prefix = self.encode(chat[0]['content'])
                ids = self.tok.apply_chat_template(chat,tokenize=True,return_dict=False)
                if ids[:len(prefix)]!=prefix or not len(prefix)<len(ids)<=self.context:
                    raise ValueError('Cannot mask prompt for this template or context length')
                x = torch.tensor([ids],device=self.device)
                labels = x.clone()
                labels[:,:len(prefix)] = -100
                optimizer.zero_grad(set_to_none=True)
                loss = self.model(input_ids=x,labels=labels,use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite STaR loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        self.model.eval().save_pretrained(output,safe_serialization=True)
        return sum(losses)/len(losses)
