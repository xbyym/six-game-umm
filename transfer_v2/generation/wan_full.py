"""Same Wan2.2 network on one 9-frame clip per batch item, without recurrent chunk copies.
Only for deterministic inference. The wrapper does not register new weights or touch the checkpoint.
Launch numerical and throughput checks in tests/test_wan_full.py before adopting it.
"""
import math,os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from modeling.vae.wan.vae2_2 import patchify,unpatchify
CL=torch.channels_last_3d
BF=torch.bfloat16
@triton.jit
def _normalize_silu(X,G,Y,COUNT,C:tl.constexpr,M:tl.constexpr,K:tl.constexpr,S:tl.constexpr):
 i=tl.program_id(0)*M+tl.arange(0,M)
 j=tl.arange(0,K)
 mask=(i[:,None]<COUNT)&(j[None,:]<C)
 k=i[:,None]*C+j[None,:]
 a=tl.load(X+k,mask,0).to(tl.float32)
 g=tl.load(G+j,j<C,0).to(tl.float32)
 length=tl.sqrt(tl.sum(a*a,1))
 z=(a/tl.maximum(length[:,None],1e-12))*S*g[None,:]
 y=z*tl.sigmoid(z)
 tl.store(Y+k,y,mask)
def norm(x,module):
 assert x.dtype==BF and module.channel_first and not isinstance(module.bias,torch.Tensor)
 x=x.contiguous(memory_format=CL)
 c=x.shape[1];count=x.numel()//c
 assert x.numel()<2**31
 y=torch.empty_like(x)
 m=8 if c<=512 else 4
 _normalize_silu[(triton.cdiv(count,m),)](x,module.gamma,y,count,c,m,triton.next_power_of_2(c),module.scale,num_warps=4)
 return y
def conv(layer,x):
 """Spatial padding internally, past temporal padding only. No future timestep contributes."""
 assert x.dtype==BF
 p=layer._padding
 if p[4]:
  x=F.pad(x,(0,0,0,0,p[4],0))
 return F.conv3d(x,layer.weight,layer.bias,stride=layer.stride,padding=(0,p[2],p[0]))
def residual(layer,x):
 r=layer.residual
 skip=x if layer.in_dim==layer.out_dim else conv(layer.shortcut,x)
 a=conv(r[2],norm(x,r[0]))
 return skip+conv(r[6],norm(a,r[3]))
def middle(layers,x):
 x=residual(layers[0],x)
 x=layers[1](x)
 return residual(layers[2],x)
def resample(layer,x):
 b,c,t,h,w=x.shape
 if layer.mode=='upsample3d':
  # The first time slot bypasses temporal upsampling. Subsequent slots share one causal convolution.
  q=conv(layer.time_conv,x[:,:,1:]).movedim(1,-1).reshape(b,t-1,h,w,2,c)
  q=q.permute(0,1,4,2,3,5).reshape(b,2*(t-1),h,w,c)
  a=torch.cat((x.movedim(1,-1)[:,:1],q),1).flatten(0,1).movedim(-1,1)
 else:
  a=x.movedim(1,-1).flatten(0,1).movedim(-1,1)
 if layer.mode.startswith('up'):
  # Nearest-exact with integer scale two duplicates each pixel, also in BF16.
  a=F.interpolate(a,scale_factor=2.,mode='nearest-exact')
  a=layer.resample[1](a)
 else:
  a=layer.resample(a)
 x=a.movedim(1,-1).unflatten(0,(b,-1)).movedim(-1,1)
 if layer.mode=='downsample3d':
  x=torch.cat((x[:,:,:1],conv(layer.time_conv,x)),dim=2)
 return x
def stage(layer,x,up):
 layers=layer.upsamples if up else layer.downsamples
 skip=layer.avg_shortcut
 h=x
 for m in layers:
  h=residual(m,h) if hasattr(m,'residual') else resample(m,h)
 if skip is None:return h
 if up:
  # Avoid repeat_interleave followed by a spatial permutation of a 5D clip.
  b,c,t,w,v=x.shape
  dt,ds,oc=skip.factor_t,skip.factor_s,skip.out_channels
  if skip.repeats==skip.factor:
   a=x.movedim(1,-1).reshape(b,t,1,w,1,v,1,c).expand(b,t,dt,w,ds,v,ds,c)
   a=a.reshape(b,t*dt,w*ds,v*ds,oc)[:,dt-1:].movedim(-1,1)
  else:
   a=skip(x,first_chunk=True)
 else:a=skip(x)
 return h+a
def head(layers,x):return conv(layers[2],norm(x,layers[0]))
class FullClip:
 def __init__(self,orig):
  self.net=orig.model
  assert not self.net.training and not any(p.requires_grad for p in self.net.parameters())
  self.scale=[e[None,:,None,None,None] for e in orig.scale]
  for m in self.net.modules():
   if isinstance(m,(torch.nn.Conv2d,torch.nn.Conv3d)):
    m.weight.data=m.weight.contiguous(memory_format=CL if m.weight.ndim==5 else torch.channels_last)
 def _encode(self,x):
  assert x.shape[1:]==(3,9,640,640)
  d=self.net.encoder
  x=conv(d.conv1,patchify(x,2).contiguous(memory_format=CL))
  for stage_block in d.downsamples:x=stage(stage_block,x,False)
  x=middle(d.middle,x)
  mu,lv=conv(self.net.conv1,head(d.head,x)).chunk(2,dim=1)
  return (mu-self.scale[0])*self.scale[1]
 def _decode(self,z):
  assert z.shape[1:]==(48,3,40,40)
  d=self.net.decoder
  x=conv(self.net.conv2,(z/self.scale[1]+self.scale[0]).contiguous(memory_format=CL))
  x=middle(d.middle,conv(d.conv1,x))
  for stage_block in d.upsamples:x=stage(stage_block,x,True)
  return unpatchify(head(d.head,x),2).float().clamp_(-1,1)
 def encode(self,x):
  # Bound cuDNN indices, including temporal padding, below signed 32-bit maximum.
  bs=int(os.getenv('VAE_ENC_TILE','6'))
  z=[self._encode(t)for t in x.split(bs)]
  return (z[0]if len(z)==1 else torch.cat(z,0)),None
 def decode(self,z):
  bs=int(os.getenv('VAE_DEC_TILE','3'))
  y=[self._decode(t)for t in z.split(bs)]
  return y[0]if len(y)==1 else torch.cat(y,0)
