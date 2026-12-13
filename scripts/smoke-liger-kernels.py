"""Offline CUDA correctness check for the optional Liger kernels used by Studio.

No downloads. Checks forward/backward against Torch and patches an existing Qwen3.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',default='1',help='Physical CUDA device index')
    parser.add_argument('--result')
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models-at-home'))
    import torch
    import torch.nn.functional as F
    from liger_kernel.transformers import LigerRMSNorm,LigerFusedLinearCrossEntropyLoss
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    from homellm.training.rl.liger_utils import apply_liger_patch_to_model
    from transformers import Qwen3Config,Qwen3ForCausalLM
    assert torch.cuda.is_available(),'CUDA required; this check must execute real kernels'
    torch.manual_seed(42)
    results={}
    # Float32 exposes numerical errors rather than hiding them in BF16 tolerance.
    x=torch.randn(12,64,device='cuda',requires_grad=True)
    y=x.detach().clone().requires_grad_()
    norm=LigerRMSNorm(64,eps=1e-6).cuda()
    reference=F.rms_norm(y,(64,),norm.weight.detach(),eps=1e-6)
    actual=norm(x)
    torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-4)
    actual.square().mean().backward();reference.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=1e-5,rtol=1e-4)
    results['rmsnorm_forward_backward']=True
    gate=torch.randn(12,64,device='cuda',requires_grad=True)
    up=torch.randn_like(gate,requires_grad=True)
    rg=gate.detach().clone().requires_grad_();ru=up.detach().clone().requires_grad_()
    actual=LigerSiLUMulFunction.apply(gate,up);reference=F.silu(rg)*ru
    torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-4)
    actual.square().mean().backward();reference.square().mean().backward()
    torch.testing.assert_close(gate.grad,rg.grad,atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(up.grad,ru.grad,atol=1e-5,rtol=1e-4)
    results['swiglu_forward_backward']=True
    hidden=torch.randn(12,64,device='cuda',requires_grad=True)
    weight=torch.randn(128,64,device='cuda',requires_grad=True)
    rh=hidden.detach().clone().requires_grad_();rw=weight.detach().clone().requires_grad_()
    labels=torch.randint(0,128,(12,),device='cuda');labels[0]=-100
    actual=LigerFusedLinearCrossEntropyLoss()(weight,hidden,labels)
    reference=F.cross_entropy(F.linear(rh,rw),labels)
    torch.testing.assert_close(actual,reference,atol=1e-4,rtol=1e-4)
    actual.backward();reference.backward()
    torch.testing.assert_close(hidden.grad,rh.grad,atol=1e-4,rtol=1e-4)
    torch.testing.assert_close(weight.grad,rw.grad,atol=1e-4,rtol=1e-4)
    results['fused_ce_forward_backward']=True
    # Exercise our optional legacy fused-GRPO wrapper against an explicit objective.
    from types import SimpleNamespace
    from homellm.training.rl.loss import LigerFusedGRPOLoss
    hidden=torch.randn(3,8,64,device='cuda',requires_grad=True)
    head=torch.nn.Linear(64,128,bias=False,device='cuda')
    rh=hidden.detach().clone().requires_grad_();rw=head.weight.detach().clone().requires_grad_()
    selected=torch.randint(0,128,(3,8),device='cuda')
    mask=torch.ones(3,8,device='cuda');mask[0,-3:]=0;mask[1,-1:]=0
    advantages=torch.tensor([.75,-.25,.5],device='cuda')
    lp=F.linear(rh,rw).log_softmax(-1).gather(-1,selected.unsqueeze(-1)).squeeze(-1)
    old=lp.detach()-.05;ref=old-.02
    fused=LigerFusedGRPOLoss(SimpleNamespace(lm_head=head),beta=.04,loss_type='grpo')
    actual,_=fused(hidden,selected,mask,advantages,old,ref)
    ratio=(lp-old).exp()
    policy=torch.maximum(-advantages[:,None]*ratio,-advantages[:,None]*ratio.clamp(.8,1.2))
    kl=(ref-lp).exp()-(ref-lp)-1
    reference=(((policy+.04*kl)*mask).sum(-1)/mask.sum(-1)).mean()
    torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-4)
    actual.backward();reference.backward()
    torch.testing.assert_close(hidden.grad,rh.grad,atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(head.weight.grad,rw.grad,atol=1e-5,rtol=1e-4)
    results['legacy_fused_grpo_forward_backward']=True
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        max_position_embeddings=128)).cuda()
    old=model.model.layers[0].input_layernorm.forward
    assert apply_liger_patch_to_model(model)
    assert model.model.layers[0].input_layernorm.forward!=old,'Existing model instance was not patched'
    ids=torch.randint(0,128,(2,16),device='cuda')
    loss=model(ids,labels=ids).loss
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.lm_head.weight.grad).all()
    assert model.lm_head.weight.grad.abs().sum()>0
    results['existing_qwen3_instance_backward']=True
    # Model Builder must train on CUDA and reload on CPU with the same state keys.
    import copy
    from homellm.models.device_safe_liger import DeviceSafeRMSNorm,DeviceSafeLayerNorm,DeviceSafeSwiGLU
    for name,module in [('rmsnorm',DeviceSafeRMSNorm(64)),('layernorm',DeviceSafeLayerNorm(64)),
                        ('swiglu',DeviceSafeSwiGLU(64,128))]:
        reference=copy.deepcopy(module)
        cpu=torch.randn(2,4,64,requires_grad=True)
        cuda=cpu.detach().cuda().requires_grad_()
        expected=reference(cpu);actual=module.cuda()(cuda)
        torch.testing.assert_close(actual.cpu(),expected,atol=1e-4,rtol=1e-4)
        actual.square().mean().backward();expected.square().mean().backward()
        torch.testing.assert_close(cuda.grad.cpu(),cpu.grad,atol=1e-4,rtol=1e-4)
        assert set(module.state_dict())==set(reference.state_dict())
        torch.testing.assert_close(module.cpu()(cpu.detach()),expected.detach(),atol=1e-4,rtol=1e-4)
        results['portable_'+name+'_cuda_backward_and_cpu_reload']=True
    results.update(success=True,device=torch.cuda.get_device_name(0),versions={n:importlib.metadata.version(n)
        for n in ['torch','transformers','liger-kernel','triton']})
    if args.result:Path(args.result).write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
