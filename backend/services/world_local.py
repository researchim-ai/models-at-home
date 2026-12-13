"""In-process architectures for locally playable pretrained DIAMOND worlds."""
import base64
from io import BytesIO
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image, ImageOps
from backend.vendor.diamond.atari.denoiser import Denoiser as AtariDenoiser, DenoiserConfig as AtariConfig
from backend.vendor.diamond.atari.inner_model import InnerModelConfig as AtariInner
from backend.vendor.diamond.atari.diffusion_sampler import DiffusionSampler as AtariSampler, DiffusionSamplerConfig as AtariSampling

REPO = 'eloialonso/diamond'
REVISION = '5d4abca9af6ab1b3ab1c6fc228cacb7281130f7f'


def download(model_id, game='Breakout', local_dir=None, offline=False):
    from huggingface_hub import snapshot_download
    if model_id != 'diamond_atari':
        raise ValueError('Unsupported local world model')
    if game not in ('Breakout', 'Pong'):
        raise ValueError('Unsupported Atari game')
    patterns = [f'atari_100k/models/{game}.pt']
    return snapshot_download(REPO, revision=REVISION, allow_patterns=patterns, local_dir=local_dir, local_files_only=offline)


def image_uri(frame):
    if isinstance(frame,torch.Tensor):
        frame = (frame.detach().float().cpu().clamp(-1,1).add(1).mul(127.5)).to(torch.uint8).permute(1,2,0).numpy()
    image = Image.fromarray(frame.astype('uint8')).convert('RGB')
    buf=BytesIO();image.save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


class LocalWorld:
    def __init__(self,c):
        torch.set_num_threads(min(4,torch.get_num_threads()))
        self.config=c
        if c['device']=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA is unavailable')
        self.device=torch.device('cuda' if c['device']!='cpu' and torch.cuda.is_available() else 'cpu')
        if c['model_id'] != 'diamond_atari':
            raise ValueError('Unsupported local world model')
        self.root=Path(c['model_path']) if c.get('model_path') else Path(download(c['model_id'],c['game'],offline=True))
        path=self.root / f"atari_100k/models/{c['game']}.pt"
        # Official checkpoint contains tensors only; never deserialize arbitrary Python objects.
        sd=torch.load(path,map_location='cpu',weights_only=True)
        def subset(prefix):return {k[len(prefix)+1:]:v for k,v in sd.items() if k.startswith(prefix+'.')}
        weights=subset('denoiser')
        actions=weights['inner_model.act_emb.0.weight'].shape[0]
        self.model=AtariDenoiser(AtariConfig(AtariInner(3,4,256,[2]*4,[64]*4,[0]*4,actions),.5,.3))
        self.model.load_state_dict(weights,strict=True);self.model.to(self.device).eval()
        self.sampler=AtariSampler(self.model,AtariSampling(c['denoising_steps']))
        self.action_names=['NOOP','FIRE','RIGHT','LEFT','RIGHTFIRE','LEFTFIRE'][:actions]
        del sd,weights
        self.reset()

    def reset(self):
        torch.manual_seed(self.config['seed'])
        self.step_number=0
        raw=self.config.get('image_base64','')
        if not raw and self.config['game']=='Breakout':
            raw=base64.b64encode((Path(__file__).resolve().parents[2]/'examples/world-local/breakout.png').read_bytes()).decode()
        if not raw: raise ValueError('Pong needs an initial game screenshot; no ROM/emulator is required')
        with Image.open(BytesIO(base64.b64decode(raw.split(',')[-1],validate=True))) as im:
            if im.width*im.height>40_000_000:raise ValueError('Seed image exceeds 40 MP')
            im=ImageOps.exif_transpose(im).convert('RGB').resize((64,64))
            x=torch.tensor(np.array(im).copy()).permute(2,0,1).float().div(255).mul(2).sub(1)
        self.obs=x[None,None].repeat(1,4,1,1,1).to(self.device);self.act=torch.zeros(1,4,dtype=torch.long,device=self.device)
        frame=self.obs[0,-1]
        return dict(frame=image_uri(frame),step=0,action_names=self.action_names,device=str(self.device),resolution=list(frame.shape[-2:]),model_id=self.config['model_id'])

    @torch.inference_mode()
    def step(self,request):
        t=time.perf_counter()
        action=request['action']
        if not 0<=action<len(self.action_names):raise ValueError('Invalid Atari action')
        self.act[:,-1]=action
        # Exactly one autoregressive transition; no future ground-truth frames are read.
        obs,_=self.sampler.sample(self.obs,self.act)
        if not torch.isfinite(obs).all():raise ValueError('Non-finite world prediction')
        output=obs
        self.obs=self.obs.roll(-1,1);self.obs[:,-1]=obs
        self.act=self.act.roll(-1,1);self.step_number+=1
        return dict(frame=image_uri(output[0]),step=self.step_number,seconds=time.perf_counter()-t,action=action)
