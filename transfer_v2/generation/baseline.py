"""Two-step flow generator with direct text conditioning, resumed from the 5K rule baseline."""
from cache import *
from tokenizers import Tokenizer
@lru_cache(None)
def tokenizer():return Tokenizer.from_file(str(P/'models/lance/Lance_3B_Video/tokenizer.json'))
@lru_cache(None)
def pieces(s):return tuple(tokenizer().encode(s,add_special_tokens=False).ids)
@lru_cache(None)
def alphabet():
 # Dense reindexing is by individual training subwords, never by sentence, game or event.
 vocab={int(k):v for k,v in json.loads((OS/'pure5k/text-vocab.json').read_text()).items()}
 tokens=sorted({x for z in CAT.values() for r in z if r['group']=='A' for x in pieces(r['rule'])})
 for i in tokens:
  if i not in vocab:vocab[i]=len(vocab)+1
 assert set(vocab.values())==set(range(1,len(vocab)+1))
 return vocab
TEXT_LENGTH=64
@lru_cache(None)
def rule_tokens(s):
 ids=tuple(alphabet()[i] for i in pieces(s))
 assert 0<len(ids)<=TEXT_LENGTH
 return ids+(0,)*(TEXT_LENGTH-len(ids))
def rules_for(records):
 return torch.tensor([rule_tokens(r['rule']) for r in records],dtype=torch.long,device='cpu')
from motion import encode_route
from flash_attn import flash_attn_func
TOKENS=310
from flash_attn.ops.triton.layer_norm import rms_norm_fn
from torch.utils.checkpoint import checkpoint

import math,random
from fused import gated,rotate
class RMS(nn.Module):
 def __init__(self,width=2048):
  super().__init__();self.weight=nn.Parameter(torch.ones(width))
 def forward(self,x):return rms_norm_fn(x,self.weight,None,eps=1e-6)

class Block(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=RMS();self.b=RMS()
  self.qkv=nn.Linear(2048,2560)
  self.qn=RMS(128);self.kn=RMS(128)
  self.o=nn.Linear(2048,2048,bias=False)
  self.up=nn.Linear(2048,22016,bias=False)
  self.down=nn.Linear(11008,2048,bias=False)
  # Depth-scaled residual initialization
  with torch.no_grad():self.o.weight.mul_(.19);self.down.weight.mul_(.19)
 def forward(self,x,c,s):
  q,k,v=self.qkv(self.a(x)).view(len(x),TOKENS,20,128).split([16,2,2],dim=2)
  q=rotate(self.qn(q),c,s);k=rotate(self.kn(k),c,s)
  h=flash_attn_func(q,k,v,causal=False).reshape(len(x),TOKENS,16,128)
  x=x+self.o(h.flatten(2))
  return x+self.down(gated(self.up(self.b(x))))
def pack(x):
 b,t=x.shape[:2]
 return x.reshape(b,t,10,4,10,4,48).transpose(3,4).reshape(b,t,100,768)
def unpack(x):
 return x.reshape(len(x),2,10,10,4,4,48).transpose(3,4).reshape(len(x),2,40,40,48)
class Video(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.ModuleList(Block() for _ in range(36))
  self.head=nn.Module()
  h=self.head
  h.rule_projection=nn.Sequential(RMS(),nn.Linear(2048,192),nn.SiLU())
  h.img=nn.Linear(768+768+192,2048)
  h.noise=nn.Linear(768,2048);h.time=nn.Sequential(nn.Linear(64,512),nn.SiLU(),nn.Linear(512,2048))
  h.action=nn.Sequential(nn.Linear(14,768),nn.SiLU(),nn.Linear(768,2048))
  h.pos=nn.Parameter(torch.randn(1,2,100,2048)*.022)
  h.norm=RMS();h.read=nn.Linear(2048,768)
  with torch.no_grad():
   nn.init.normal_(h.read.weight,std=.0007);h.read.bias.zero_()
  h.route=nn.Sequential(nn.Linear(25,256),nn.SiLU(),nn.Linear(256,2048))
  # Keep the original dense input cues as a controlled baseline. These additional
  # 100+10 tokens each have their own state and participate in all 36 layers.
  h.start=nn.Linear(768,2048)
  h.waypoint=nn.Sequential(nn.Linear(5,256),nn.SiLU(),nn.Linear(256,2048))
  h.start_pos=nn.Parameter(torch.randn(1,100,2048)*.022)
  h.waypoint_pos=nn.Parameter(torch.randn(1,2,5,2048)*.022)
  t,y,x=torch.meshgrid(torch.arange(2),torch.arange(10),torch.arange(10),indexing='ij')
  f=1e6**(-torch.arange(0,128,2).float()/128)
  def grid(t0):
   return torch.stack((torch.full_like(x[0],t0),y[0],x[0]),-1).reshape(100,3)
  def plan(t0):return torch.arange(t0,t0+5)[:,None].expand(-1,3)
  positions=torch.cat((grid(0),plan(0),grid(4),plan(4),grid(8)),0)
  phase=torch.cat([v.reshape(-1,1)*w for v,w in zip(positions.T,f.split([16,24,24]))],1).repeat(1,2)[:,None]
  assert phase.shape==(310,1,128)
  self.register_buffer('coords',torch.stack([x[0],y[0]],-1).view(1,1,100,1,2).float(),persistent=False)
  self.register_buffer('rc',phase.cos().bfloat16(),persistent=False);self.register_buffer('rs',phase.sin().bfloat16(),persistent=False)
  self.register_buffer('f',2*math.pi*torch.linspace(1,32,32),persistent=False)
  yy,xx=torch.meshgrid(torch.arange(40),torch.arange(40),indexing='ij')
  self.register_buffer('local_cells',torch.stack([xx+.5,yy+2.0],-1).view(1,1,1,1600,2),persistent=False)
  # Allocate after all original weights so shared layers have the same random draws.
  h.rule_embedding=nn.Embedding(1+len(alphabet()),32,padding_idx=0)
  self.ck=int(os.getenv('GC_BLOCKS','0'))
 def forward(self,rule_ids,act,static,x,t,route):
  h=self.head;b=len(rule_ids)
  # Keep token order by concatenating all 64 embedding slots before projection.
  # The 192 rule features replace the original visual condition, with no extra queries.
  assert rule_ids.shape==(b,TEXT_LENGTH)
  v=h.rule_projection(h.rule_embedding(rule_ids).flatten(1))[:,None].expand(-1,100,-1)
  img=pack(static.bfloat16())
  condition=act.float()
  history=F.pad(condition[:,:1],(0,0,1,0))
  ctrl=torch.cat([history,condition,torch.eye(2,device=x.device)[None].expand(b,-1,-1)],2)
  conditioning=h.action(ctrl.bfloat16())[:,:,None]
  features=h.img(torch.cat([img[:,0:1].expand(-1,2,-1,-1),img[:,1:],v[:,None].expand(-1,2,-1,-1)],-1))
  dt=t[:,None]*self.f.float()
  context=features+h.route(encode_route(route,self.coords))*.6+h.pos+conditioning+h.time(torch.cat([dt.cos(),dt.sin()],1).bfloat16())[:,None,None]
  start=h.start(img[:,0])+h.start_pos
  frac=torch.linspace(0,1,5,device=route.device).view(1,1,5,1).expand(b,2,5,1)
  points=torch.cat([route,F.pad(route.diff(dim=2),(0,0,1,0)),frac],-1)
  trajectory=h.waypoint(points.bfloat16())+h.waypoint_pos
  # [100 start,5 route A,100 video A,5 route B,100 video B]
  seq=torch.cat([start,torch.cat((trajectory,context+h.noise(pack(x).bfloat16())),2).flatten(1,2)],1)
  assert seq.shape==(b,TOKENS,2048)
  a=seq
  for i,layer in enumerate(self.layers):
   inp=(a,self.rc,self.rs)
   a=checkpoint(layer,*inp,use_reentrant=False,preserve_rng_state=False) if self.training and i<self.ck else layer(*inp)
   if i in (8,17,26):
    # Reinject the original context on video queries only.
    z=a[:,100:].reshape(b,2,105,2048)
    a=torch.cat((a[:,:100],torch.cat((z[:,:,:5],z[:,:,5:]+context*.35),2).flatten(1,2)),1)
  a=h.norm(a[:,100:].reshape(b,2,105,2048)[:,:,5:].contiguous())
  # Single latent output for the entire frame. No local RGB branch or compositing.
  return unpack(h.read(a)).float()
def objective(net,data,draws):
 static,rule_ids,act,xy,route,effect,target=data
 t,noise=draws
 t=.15+.85*t;t=torch.where(t>.82,1.,t)
 clean=target.float()-static[:,1:].float()
 x=torch.lerp(clean,noise,t[:,None,None,None,None])
 # Flow in static-residual coordinates, parameterized by the clean end point.
 pred=net(rule_ids,act,static,x,t,route)
 mag=clean.abs().mean(-1)
 weights=1+30*(mag/.28).clamp(0,1).square()
 sq=(pred-clean).square().mean(-1)
 video=((sq*weights).sum((1,2,3))/weights.sum((1,2,3))).mean()
 # Focus on the latent regions that change under a rule change, directly from the two video targets.
 # Weight maps come solely from training targets. Never pass a map to Video.forward.
 extra=(sq*effect).sum((1,2,3))/effect.sum((1,2,3)).clamp_min(1)
 video=video+.5*extra.mean()
 # The true path is used only in training losses and target construction.
 truth=torch.stack((xy[:,1:5],xy[:,5:]),1)*40
 delta=(truth[...,None,:]-net.local_cells.float())*.5
 mask=(-.55*delta.square().sum(-1)).exp().amax(2).view(-1,2,40,40)
 local_z=((sq*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)).mean()
 return video+.35*local_z,video.detach(),local_z.detach()
@torch.no_grad()
def sample(net,batch,noise,steps=4):
 static,rule_ids,act,route=batch
 x=noise
 for n in range(steps,0,-1):
  pred=net(rule_ids,act,static,x,torch.full((len(rule_ids),),n/steps,device=act.device),route)
  x=x.lerp(pred,1/n)
 return torch.cat([static[:,:1].float(),static[:,1:].float()+x],1)
from encode import blocks

from route import segment

def slab_copy(rows,shape):
 mem=torch.empty((len(rows),*shape),dtype=BF,pin_memory=True)
 torch.stack(rows,out=mem)
 return mem.cuda(non_blocking=True)
def conditions(rows,anchors):
 act=F.one_hot(torch.tensor([[A.index(a) for a in r['actions']] for r in rows]),6).bool()
 route=torch.from_numpy(np.stack([segment(r,xy) for r,xy in zip(rows,anchors)]))
 return act,route
