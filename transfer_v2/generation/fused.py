"""SwiGLU on a contiguous pair of BF16 projections, with BF16 intermediate rounding."""
import os,torch,triton
import triton.language as tl
@triton.jit
def _sw(X,Y,G,DX,W:tl.constexpr,B:tl.constexpr,BWD:tl.constexpr):
 j=tl.program_id(0)*B+tl.arange(0,B)
 i=(j//W)*(2*W)+j%W
 a=tl.load(X+i).to(tl.float32)
 b=tl.load(X+i+W).to(tl.float32)
 sig=tl.sigmoid(a)
 act=(a*sig).to(tl.bfloat16).to(tl.float32)
 if BWD:
  g=tl.load(G+j).to(tl.float32)
  da=(g*b).to(tl.bfloat16).to(tl.float32)*sig*(1+a*(1-sig))
  tl.store(DX+i,da);tl.store(DX+i+W,g*act)
 else:tl.store(Y+j,act*b)
class Fast(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):
  assert x.is_contiguous() and x.dtype==torch.bfloat16
  w=x.shape[-1]//2;assert x.numel()%1024==0
  out=x.new_empty((*x.shape[:-1],w))
  _sw[(out.numel()//512,)](x,out,None,None,w,512,False)
  ctx.save_for_backward(x)
  return out
 @staticmethod
 def backward(ctx,dy):
  x,=ctx.saved_tensors
  dx=torch.empty_like(x)
  _sw[(dy.numel()//512,)](x,None,dy.contiguous(),dx,x.shape[-1]//2,512,True)
  return dx
def plain(x):
 a,b=x.chunk(2,-1)
 return torch.nn.functional.silu(a)*b
gated=Fast.apply if os.getenv('FUSE_SW','1')=='1' else plain

@triton.jit
def _rotate(X,C,S,Out,H:tl.constexpr,B:tl.constexpr,ADJ:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    col=j%128
    pos=((j//(128*H))%310)*128+col
    a=tl.load(X+j).to(tl.float32)
    b=tl.load(X+(j^64)).to(tl.float32)
    c=tl.load(C+pos).to(tl.float32)
    s=tl.load(S+pos).to(tl.float32)
    b=tl.where(col<64,b,-b) if ADJ else tl.where(col<64,-b,b)
    x=(a*c).to(tl.bfloat16).to(tl.float32)
    y=(b*s).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+j,x+y)
def spin(t,c,s,adjoint):
    assert t.dtype==torch.bfloat16 and t.ndim==4 and t.shape[1]==310 and t.size(-1)==128
    assert c.shape==s.shape==(310,1,128)and c.is_contiguous()and s.is_contiguous()and t.numel()%512==0
    z=t.contiguous();out=torch.empty_like(z)
    _rotate[(z.numel()//512,)](z,c,s,out,t.size(2),512,adjoint)
    return out
class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,c,s):
        ctx.save_for_backward(c,s)
        return spin(x,c,s,False)
    @staticmethod
    def backward(ctx,g):
        c,s=ctx.saved_tensors
        return spin(g,c,s,True),None,None
def reference_rotation(t,c,s):
    a,b=t.chunk(2,-1)
    return t*c+torch.cat([-b,a],-1)*s
rotate=Rotate.apply if os.getenv('FUSE_ROPE','1')=='1' else reference_rotation
