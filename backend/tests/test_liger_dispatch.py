"""Prevent silently applying a different architecture's kernels."""
import sys
from types import ModuleType,SimpleNamespace
from unittest.mock import Mock
import pytest
from homellm.training.rl import liger_utils


@pytest.mark.parametrize('kind,name',[
    ('qwen2','apply_liger_kernel_to_qwen2'),('qwen3','apply_liger_kernel_to_qwen3'),
    ('gemma2','apply_liger_kernel_to_gemma2'),('llama','apply_liger_kernel_to_llama')])
def test_patches_existing_correct_architecture_and_preserves_peft(monkeypatch,kind,name):
    kernels=ModuleType('liger_kernel.transformers');patch=Mock();setattr(kernels,name,patch)
    package=ModuleType('liger_kernel');package.transformers=kernels
    monkeypatch.setitem(sys.modules,'liger_kernel',package)
    monkeypatch.setitem(sys.modules,'liger_kernel.transformers',kernels)
    monkeypatch.setattr(liger_utils,'is_liger_available',lambda:True)
    base=SimpleNamespace(config=SimpleNamespace(model_type=kind))
    wrapper=SimpleNamespace(get_base_model=lambda:base)
    assert liger_utils.apply_liger_patch_to_model(wrapper)
    assert patch.call_args.kwargs['model'] is base
    assert patch.call_args.kwargs['fused_linear_cross_entropy'] is False
    assert patch.call_args.kwargs['cross_entropy'] is False


@pytest.mark.parametrize('kind',['qwen3_vl','qwen3_moe','qwen3_5','gemma3','phi4','mixtral','homellm'])
def test_does_not_patch_a_different_architecture(monkeypatch,kind):
    monkeypatch.setattr(liger_utils,'is_liger_available',lambda:True)
    model=SimpleNamespace(config=SimpleNamespace(model_type=kind))
    assert not liger_utils.apply_liger_patch_to_model(model)


@pytest.mark.parametrize('kind',['rmsnorm','layernorm','swiglu','liger_rmsnorm','liger_layernorm','liger_swiglu'])
def test_blueprint_liger_blocks_run_on_cpu_and_preserve_checkpoint_keys(kind):
    import torch
    from homellm.models.blocks import get_block
    params={'intermediate_size':32}
    torch.manual_seed(42)
    actual,_=get_block(kind)(params,16,False)
    ordinary=kind.removeprefix('liger_')
    torch.manual_seed(42)
    reference,_=get_block(ordinary)({**params,'use_liger':False},16,False)
    reference.load_state_dict(actual.state_dict(),strict=True)
    x=torch.randn(2,4,16,requires_grad=True);y=x.detach().clone().requires_grad_()
    a=actual(x);b=reference(y)
    torch.testing.assert_close(a,b)
    a.square().sum().backward();b.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad)
    for key,value in actual.named_parameters():
        torch.testing.assert_close(value.grad,dict(reference.named_parameters())[key].grad)


@pytest.mark.parametrize('family',['dense','moe'])
def test_home_with_liger_enabled_still_trains_on_cpu(family):
    import torch
    if family=='dense':
        from homellm.models.home_model import HomeConfig as Config,HomeForCausalLM as Model
    else:
        from homellm.models.home_model_moe import HomeMoEConfig as Config,HomeMoEForCausalLM as Model
    model=Model(Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=4,max_position_embeddings=32,num_experts=2,num_experts_per_tok=1,
        use_liger=True,dropout=0.))
    ids=torch.randint(0,32,(2,8));loss=model(ids,labels=ids).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())


def test_liger_runtime_availability_respects_cpu_even_if_import_was_cached(monkeypatch):
    monkeypatch.setattr(liger_utils,'_LIGER_AVAILABLE',True)
    monkeypatch.setattr(liger_utils.torch.cuda,'is_available',lambda:False)
    assert not liger_utils.is_liger_available()
    monkeypatch.setattr(liger_utils.torch.cuda,'is_available',lambda:True)
    monkeypatch.setenv('ACCELERATE_USE_CPU','true')
    assert not liger_utils.is_liger_available()
