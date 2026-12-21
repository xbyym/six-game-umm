"""Causal depthwise convolution for a frozen width-four filter, including a differentiable input path."""
import torch,triton
import triton.language as tl
@triton.jit
def _forward(x,w,y,h,L:tl.constexpr,C:tl.constexpr,B:tl.constexpr,SAVE:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 t=(i//C)%L;ch=i%C
 z=tl.zeros([B],tl.float32)
 for k in tl.static_range(4):
  xk=tl.load(x+i-(3-k)*C,t>=3-k,0.).to(tl.float32)
  wk=tl.load(w+4*ch+k).to(tl.float32)
  z=z+xk*wk
 a=z.to(tl.bfloat16).to(tl.float32)
 if SAVE:tl.store(h+i,a)
 tl.store(y+i,a*tl.sigmoid(a))
@triton.jit
def _backward(g,w,h,dx,L:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 t=(i//C)%L;ch=i%C
 v=tl.zeros([B],tl.float32)
 for k in tl.static_range(4):
  j=i+(3-k)*C;ok=t+(3-k)<L
  a=tl.load(h+j,ok,0.).to(tl.float32)
  grad=tl.load(g+j,ok,0.).to(tl.float32)
  sig=tl.sigmoid(a)
  coeff=tl.load(w+4*ch+k).to(tl.float32)
  v+=coeff*(grad*sig*(1.+a*(1.-sig))).to(tl.bfloat16).to(tl.float32)
 tl.store(dx+i,v)
class Depthwise(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w,save):
  assert not w.requires_grad and w.is_contiguous()and x.is_contiguous() and x.dtype==w.dtype==torch.bfloat16
  b,t,c=x.shape;assert c%512==0 and w.shape==(c,4)
  y=torch.empty_like(x);h=torch.empty_like(x)if save else None
  _forward[(x.numel()//512,)](x,w,y,h,t,c,512,save)
  if save:ctx.save_for_backward(h,w)
  return y
 @staticmethod
 def backward(ctx,dy):
  h,w=ctx.saved_tensors;_,t,c=h.shape
  dx=torch.empty_like(h)
  _backward[(h.numel()//512,)](dy.contiguous(),w,h,dx,t,c,512)
  return dx,None,None
def causal(x,weight,bias,activation,seq_idx=None):
 assert bias is None and activation in ('silu','swish')and seq_idx is None
 z=x.transpose(1,2).contiguous()
 return Depthwise.apply(z,weight,torch.is_grad_enabled()and z.requires_grad).transpose(1,2)
