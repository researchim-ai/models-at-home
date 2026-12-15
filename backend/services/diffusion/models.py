"""Small auditable native denoisers; no causal mask in the text model."""
import math
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F

class ImageDenoiser(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,width))
        self.input=nn.Conv2d(3,width,3,padding=1)
        self.blocks=nn.Sequential(nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),
            nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
        self.output=nn.Conv2d(width,3,3,padding=1)
    def forward(self,x,t):
        frequencies=torch.exp(-math.log(10000)*torch.arange(16,device=x.device)/15)
        phase=t.float()[:,None]*frequencies[None]
        time=self.time(torch.cat([phase.sin(),phase.cos()],-1))[:,:,None,None]
        h=self.input(x)+time
        return self.output(h+self.blocks(h))

class MaskedTextModel(nn.Module):
    def __init__(self,width=64,layers=2,max_length=512):
        super().__init__()
        self.tokens=nn.Embedding(260,width,padding_idx=259)
        self.positions=nn.Embedding(max_length,width)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*4,dropout=0.,batch_first=True,activation='gelu'),layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width); self.head=nn.Linear(width,260)
    def forward(self,input_ids,attention_mask=None):
        pos=torch.arange(input_ids.shape[1],device=input_ids.device)
        h=self.tokens(input_ids)+self.positions(pos)
        h=self.encoder(h,src_key_padding_mask=(~attention_mask.bool()) if attention_mask is not None else None)
        return SimpleNamespace(logits=self.head(self.norm(h)))


def masked_loss(model,ids,eligible,attention_mask,mask_id):
    # A per-example random corruption time. Only eligible response/text positions
    # are corrupted; padding and conditioning are excluded from numerator/denominator.
    probability=.001+.999*torch.rand(ids.shape[0],1,device=ids.device)
    selected=(torch.rand(ids.shape,device=ids.device)<probability)&eligible
    corrupted=ids.masked_fill(selected,mask_id)
    logits=model(corrupted,attention_mask=attention_mask).logits
    loss=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),ids.reshape(-1),reduction='none').view_as(ids)
    return ((loss*selected)/probability).sum()/eligible.sum().clamp_min(1)


@torch.inference_mode()
def sample_text(model,prompt,length,steps,mask_id,temperature=0.,forbidden=()):
    # Reveal the most confident still-masked positions. Prefix is immutable.
    x=torch.full((1,prompt.shape[1]+length),mask_id,dtype=torch.long,device=prompt.device)
    x[:,:prompt.shape[1]]=prompt
    attention=torch.ones_like(x)
    for step in range(steps):
        mask=x==mask_id;mask[:,:prompt.shape[1]]=False
        logits=model(x,attention_mask=attention).logits.float()
        logits[:,:,list({mask_id,*forbidden})]=-torch.inf
        if temperature:
            noise=-torch.empty_like(logits).exponential_().log()
            predicted=(logits/temperature+noise).argmax(-1)
        else:predicted=logits.argmax(-1)
        confidence=logits.softmax(-1).gather(-1,predicted.unsqueeze(-1)).squeeze(-1).masked_fill(~mask,-torch.inf)
        count=int(mask.sum()); reveal=math.ceil(count/(steps-step))
        if reveal:
            positions=confidence[0].topk(reveal).indices
            x[0,positions]=predicted[0,positions]
    return x[:,prompt.shape[1]:]


def schedule(device,kind='linear'):
    if kind=='cosine':
        time=torch.linspace(0,1,1001,device=device,dtype=torch.float64)
        cumulative=torch.cos((time+.008)/1.008*math.pi/2).square()
        beta=(1-cumulative[1:]/cumulative[:-1]).clamp(max=.999).float()
    elif kind=='linear':beta=torch.linspace(.0001,.02,1000,device=device)
    else:raise ValueError('Unknown diffusion noise schedule')
    return beta,(1-beta).cumprod(0)

@torch.inference_mode()
def sample_images(model,size,steps,device,generator,noise_schedule='linear'):
    _,alpha=schedule(device,noise_schedule)
    x=torch.randn(1,3,size,size,device=device,generator=generator)
    # Deterministic DDIM discretization of the trained DDPM noise schedule.
    times=torch.linspace(999,0,steps,device=device).long()
    for index,t in enumerate(times):
        noise=model(x,t.expand(x.shape[0]))
        clean=((x-(1-alpha[t]).sqrt()*noise)/alpha[t].sqrt()).clamp(-1,1)
        previous=alpha[times[index+1]] if index+1<len(times) else x.new_tensor(1.)
        x=previous.sqrt()*clean+(1-previous).sqrt()*noise
    return x.clamp(-1,1)


NATIVE_SIZES = {
    'nano': {'image_width':16, 'text_width':32, 'text_layers':1},
    'tiny': {'image_width':32, 'text_width':64, 'text_layers':2},
    'small': {'image_width':64, 'text_width':128, 'text_layers':4},
}

class TimeResidual(nn.Module):
    def __init__(self, incoming, outgoing, time_width):
        super().__init__()
        self.first=nn.Sequential(nn.GroupNorm(4,incoming),nn.SiLU(),nn.Conv2d(incoming,outgoing,3,padding=1))
        self.time=nn.Sequential(nn.SiLU(),nn.Linear(time_width,outgoing))
        self.second=nn.Sequential(nn.GroupNorm(4,outgoing),nn.SiLU(),nn.Conv2d(outgoing,outgoing,3,padding=1))
        self.skip=nn.Conv2d(incoming,outgoing,1) if incoming!=outgoing else nn.Identity()
    def forward(self,x,time):
        hidden=self.first(x)+self.time(time)[:,:,None,None]
        return (self.skip(x)+self.second(hidden))/math.sqrt(2)

class TinyUNet(nn.Module):
    """Three spatial scales, timestep-conditioned ResNets and skip connections."""
    def __init__(self,width=32):
        super().__init__()
        self.time=nn.Sequential(nn.Linear(32,width*4),nn.SiLU(),nn.Linear(width*4,width*4))
        self.input=nn.Conv2d(3,width,3,padding=1)
        self.enc1=TimeResidual(width,width,width*4)
        self.down1=nn.Conv2d(width,width*2,3,stride=2,padding=1)
        self.enc2=TimeResidual(width*2,width*2,width*4)
        self.down2=nn.Conv2d(width*2,width*4,3,stride=2,padding=1)
        self.middle=TimeResidual(width*4,width*4,width*4)
        self.up2=nn.Conv2d(width*4,width*2,3,padding=1)
        self.dec2=TimeResidual(width*4,width*2,width*4)
        self.up1=nn.Conv2d(width*2,width,3,padding=1)
        self.dec1=TimeResidual(width*2,width,width*4)
        self.output=nn.Sequential(nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,3,3,padding=1))
    def forward(self,x,t):
        frequencies=torch.exp(-math.log(10000)*torch.arange(16,device=x.device)/15)
        phase=t.float()[:,None]*frequencies[None]
        time=self.time(torch.cat([phase.sin(),phase.cos()],-1))
        first=self.enc1(self.input(x),time)
        second=self.enc2(self.down1(first),time)
        hidden=self.middle(self.down2(second),time)
        hidden=self.up2(F.interpolate(hidden,size=second.shape[-2:],mode='nearest'))
        hidden=self.dec2(torch.cat([hidden,second],1),time)
        hidden=self.up1(F.interpolate(hidden,size=first.shape[-2:],mode='nearest'))
        return self.output(self.dec1(torch.cat([hidden,first],1),time))


def create_native(config):
    size=NATIVE_SIZES[config.get('native_size','tiny')]
    if config['model_id']=='native_mdlm':return MaskedTextModel(size['text_width'],size['text_layers'])
    from .transport import METHODS
    if config['model_id'] in METHODS or config['model_id']=='native_unet':return TinyUNet(size['image_width'])
    if config['model_id']=='native_ddpm':return ImageDenoiser(size['image_width'])
    raise ValueError('Not a native diffusion model')


def native_parameters(config):
    # Count actual architecture parameters without allocating weights or touching GPU.
    with torch.device('meta'):model=create_native(config)
    return sum(parameter.numel() for parameter in model.parameters())
