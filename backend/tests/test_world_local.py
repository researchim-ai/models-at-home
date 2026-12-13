import pytest
torch=pytest.importorskip('torch')
from backend.vendor.diamond.atari.denoiser import Denoiser,DenoiserConfig
from backend.vendor.diamond.atari.inner_model import InnerModelConfig
from backend.vendor.diamond.atari.diffusion_sampler import DiffusionSampler,DiffusionSamplerConfig


def test_embedded_architecture_denoises_and_keeps_context_unmodified():
    torch.set_num_threads(2);torch.manual_seed(42)
    model=Denoiser(DenoiserConfig(InnerModelConfig(3,4,16,[1,1],[8,16],[False,False],4),.5,.3)).eval()
    obs=torch.rand(1,4,3,16,16)*2-1;act=torch.zeros(1,4,dtype=torch.long)
    initial=obs.clone()
    predicted,trajectory=DiffusionSampler(model,DiffusionSamplerConfig(3)).sample(obs,act)
    assert predicted.shape==(1,3,16,16) and torch.isfinite(predicted).all()
    assert torch.equal(obs,initial) and len(trajectory)==4
