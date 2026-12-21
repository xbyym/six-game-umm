"""No teacher vectors, probabilities or rule text are accepted by the discrete generator."""
from commonp import *
from unittest.mock import patch
import generative as g
import torch
from labeling import EventTable
class LabelBlock(g.Block):
 # The native block asserts that K/V are detached. This equivalent implementation also differentiates
 # the discrete table. Its result is checked against the original frozen native attention below.
 def forward(self,x,c,s,kv,layout):
  assert self.training==kv.requires_grad and kv.shape==(len(x),2,2,2,128)and layout is None
  q,k,v=self.qkv(self.a(x)).view(len(x),g.TOKENS,20,128).split([16,2,2],dim=2)
  q=g.rotate(self.qn(q),c,s);k=g.rotate(self.kn(k),c,s)
  keys=torch.cat((kv[:,0],k),dim=1)
  values=torch.cat((kv[:,1],v),dim=1)
  h=g.flash_attn_func(q,keys,values,causal=False)
  x=x+self.o(h.flatten(2))
  return x+self.down(g.gated(self.up(self.b(x))))
class Explicit(g.Video):
 def __init__(self):
  assert g.native and g.event_only and os.getenv('GC_BLOCKS','0')=='0'
  with patch.object(g,'Block',LabelBlock):super().__init__()
  self.head.labels=EventTable()
  assert len(self.layers)==36 and all(type(b)==LabelBlock for b in self.layers)
  self._tested=False
 def forward(self,vis,act,static,x,t,route,memory):
  ids,layout=memory
  assert layout is None and (vis is act or torch.equal(vis,act)) and ids.shape==(len(x),2)
  kv=self.head.labels(ids)
  assert kv.shape==(len(x),36,2,2,2,128)and kv.dtype==torch.bfloat16
  return super().forward(vis,act,static,x,t,route,(kv,None))
 @torch.no_grad()
 def audit(self):
  self.eval()
  x=torch.arange(32,device='cuda').view(-1,1).expand(-1,2)
  y=self.head.labels(x)
  assert y.shape==(32,36,2,2,2,128)
  assert torch.isfinite(y).all()
  assert torch.equal(y[1:2],self.head.labels(x[1:2]))
  assert torch.equal(y.flip(0),self.head.labels(x.flip(0)))
  for h in [0,1]:
   assert len(set(sha(a.tobytes())for a in y[:,:,:,h].contiguous().cpu().view(torch.int16).numpy()))==32
  changed=x.clone();changed[:,1]=x[:,1].roll(1)
  other=self.head.labels(changed)
  assert torch.equal(y[:,:,:,0],other[:,:,:,0])and torch.equal(y.roll(1,0)[:,:,:,1],other[:,:,:,1])
  gen=torch.Generator(device='cuda').manual_seed(4770)
  value=torch.randn((2,310,2048),device='cuda',dtype=torch.bfloat16,generator=gen)
  for j in (0,17,35):
   args=value,self.rc,self.rs,y[:2,j],None
   b=self.layers[j]
   assert torch.equal(b(*args),g.Block.forward(b,*args))
  self._tested=True
