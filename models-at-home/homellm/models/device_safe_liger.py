"""Optional Triton operations with portable parameters and a Torch CPU path.

Choose by the input device at forward time: models are commonly built on CPU,
trained on CUDA, then loaded on CPU again. Keep state keys identical in both paths.
"""
import torch
import torch.nn.functional as F
from torch import nn


class DeviceSafeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(hidden_size))
        self.eps=eps

    def forward(self,x):
        if x.is_cuda:
            from liger_kernel.ops import LigerRMSNormFunction
            return LigerRMSNormFunction.apply(x,self.weight,self.eps,0.0,'llama',False,None)
        normalized=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)
        return self.weight*normalized.to(x.dtype)


class DeviceSafeLayerNorm(nn.LayerNorm):
    def forward(self,x):
        if x.is_cuda:
            from liger_kernel.ops import LigerLayerNormFunction
            return LigerLayerNormFunction.apply(x,self.weight,self.bias,self.eps)
        return F.layer_norm(x,self.normalized_shape,self.weight,self.bias,self.eps)


class DeviceSafeSwiGLU(nn.Module):
    def __init__(self,hidden_size,intermediate_size):
        super().__init__()
        # Match the blueprint's ordinary SwiGLU names and initialization order.
        self.w1=nn.Linear(hidden_size,intermediate_size,bias=False)
        self.w2=nn.Linear(intermediate_size,hidden_size,bias=False)
        self.w3=nn.Linear(hidden_size,intermediate_size,bias=False)

    def forward(self,x):
        gate,up=self.w1(x),self.w3(x)
        if x.is_cuda:
            from liger_kernel.ops import LigerSiLUMulFunction
            hidden=LigerSiLUMulFunction.apply(gate,up)
        else:
            hidden=F.silu(gate)*up
        return self.w2(hidden)
