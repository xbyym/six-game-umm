import os,time,json,math,torch,numpy as np
from types import MethodType
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from functools import lru_cache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from delta import training_delta
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from qkernels import settings
settings()
def hybrid_delta(q,k,v,**kw):
 if os.getenv('SLOW_DELTA')=='1':return training_delta(q,k,v,**kw)
 if q.size(1)<=4 and not torch.is_grad_enabled():
  return fused_recurrent_gated_delta_rule(q,k,v,**kw)
 return chunk_gated_delta_rule(q,k,v,**kw)
from mixed_data import *
fixed=json.load(open("mechanics.json"))
BF=torch.bfloat16

def vision_attention(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,**kwargs):
 n=len(cu_seqlens)-1
 q,k,v=self.qkv(hidden_states).reshape(-1,3,self.num_heads,self.head_dim).unbind(1)
 q,k=hf.apply_rotary_pos_emb_vision(q,k,*position_embeddings)
 def batch(x):return x.reshape(n,-1,self.num_heads,self.head_dim).transpose(1,2)
 a=F.scaled_dot_product_attention(batch(q),batch(k),batch(v),dropout_p=0.,scale=self.scaling)
 return self.proj(a.transpose(1,2).reshape_as(hidden_states))

def patches(rgb):
 x=rgb.float().permute(0,3,1,2)/127.5-1
 x=x.reshape(len(rgb),3,20,2,16,20,2,16).permute(0,2,5,3,6,1,4,7)
 return x.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).to(BF)
from types import SimpleNamespace
from safetensors.torch import save_file,load_file
class Memory:
 """A read-only parent can be shared by several observations. Only the new state is written."""
 def __init__(self,layers=None):
  self.layers=[SimpleNamespace() for _ in range(64)] if layers is None else layers
 def has_previous_state(self,idx):
  return hasattr(self.layers[idx],'conv_states')
 def update_conv_state(self,x,idx):
  self.layers[idx].conv_states=x.contiguous();return x
 def update_recurrent_state(self,x,idx):
  self.layers[idx].recurrent_states=x;return x
 def update(self,k,v,idx):
  item=self.layers[idx]
  if hasattr(item,'keys'):
   k=torch.cat((item.keys,k),dim=-2);v=torch.cat((item.values,v),dim=-2)
  item.keys=k;item.values=v;return k,v
 def branch(self,n):
  return Memory([SimpleNamespace(**{k:v.expand(n,*v.shape[1:]) for k,v in vars(l).items()}) for l in self.layers])
 def length(self):
  return self.layers[3].keys.shape[-2] if hasattr(self.layers[3],'keys') else 0

class EventIO(nn.Module):
 def __init__(self,seed):
  super().__init__()
  self.action=nn.Embedding.from_pretrained(seed[:6].clone(),freeze=False)
  self.query=nn.Parameter(seed[6].clone())
  self.classifier=nn.Parameter(torch.randn(NC,seed.size(1),device=seed.device,dtype=torch.float32).mul_(0.007).to(BF))
  if AUX:self.states=nn.Parameter(torch.randn(NS,seed.size(1),device=seed.device,dtype=torch.float32).mul_(.003).to(BF))
 def pair(self,ids):
  action=self.action(ids)
  return torch.stack([action,self.query.expand_as(action)],dim=-2).flatten(1,2)
 def logits(self,z):
  return F.linear(F.normalize(z.float(),dim=-1)*math.sqrt(z.size(-1)),self.classifier.float())
 def save(self,d):
  save_file({k:v.detach().cpu().contiguous() for k,v in self.state_dict().items()},str(d/'event_io.safetensors'))
 def load(self,d):
  z=load_file(str(d/'event_io.safetensors'))
  if z['classifier'].size(0)==8:
   c=z['classifier'];w=self.classifier.detach().clone()
   w[8:]=w[8:]*.08+c.float().mean(0).to(w)
   w[:8]=c;z['classifier']=w
   if AUX:z['states']=self.states.detach()
  self.load_state_dict(z)

class Tasks:
 def __init__(self,proc,core,native=None):
  self.proc=proc;self.core=core
  self.vis=core.model.visual;self.lm=core.model.language_model
  for blk in self.vis.blocks:blk.attn.forward=MethodType(vision_attention,blk.attn)
  self.linears=[b.linear_attn for b in self.lm.layers if hasattr(b,'linear_attn')]
  if os.getenv('FAST_CONV','1')=='1':
   from qconv import causal
   for m in self.linears:
    assert not m.conv1d.weight.requires_grad and m.conv1d.weight.shape==(10240,1,4)
    m.causal_conv1d_fn=causal
  self.infer=hybrid_delta
  self.rules=rules
  enc=lambda s:proc.tokenizer.encode(s,add_special_tokens=False)
  self.instructions=[V['games'][g]+'\n【固定玩法】\n'+'\n'.join(fixed[g])+'\n【创作者规则】\n'+r+'\n每次按键后只报新触发的事件。无事件也可能发生移动。'for g,r in rules]
  self.invalid=torch.tensor([[k>=len(classes[g])for k in range(NC)]for g,r in rules],device='cuda')
  self.pre=[enc(t)for t in self.instructions]
  self.image=enc('<|vision_start|>'+'<|image_pad|>'*400+'<|vision_end|><|im_end|>\n<|im_start|>assistant\n')
  assert len(self.image)>401 and self.image[1:401]==[core.config.image_token_id]*400
  self.m=len(self.image)
  sent=[p+self.image+[0]*4 for p in self.pre]
  self.L=((max(map(len,sent))+31)//32)*32
  ids=[];positions=[];loc=[]
  for i,seq in enumerate(sent):
   ids0=torch.tensor(seq);im=ids0.eq(core.config.image_token_id)
   pos,_=core.model.get_rope_index(ids0[None],im.long()[None],torch.tensor([[1,40,40]]))
   ids.append(F.pad(ids0,(0,self.L-len(seq))))
   positions.append(F.pad(pos[:,0],(0,self.L-len(seq))))
   loc.append(len(self.pre[i]))
  self.ids=torch.stack(ids).cuda();self.pos=torch.stack(positions,1).cuda()
  self.loc=torch.tensor(loc,device='cuda')
  types=torch.full_like(self.ids,-1)
  for j,((g,r),n) in enumerate(zip(rules,loc)):
   pre=self.instructions[j].split('【创作者规则】')[0]+'【创作者规则】\n'
   types[j,:n+self.m]=0
   types[j,len(enc(pre)):len(enc(pre+r+'\n'))]=1
   types[j,n+1:n+401]=2
   types[j,n+self.m:n+self.m+4]=torch.tensor([3,4,3,4])
  self.types=types
  self.mask=torch.ones(self.L,self.L,device='cuda',dtype=torch.bool).tril()[None,None]
  torch.manual_seed(812)
  # This is a one-off initialization. A forward pass only looks up the six IDs.
  with torch.no_grad():
   pieces=[enc(x) for x in [*V['actions'].values(),'事件']]
   init=torch.stack([self.lm.embed_tokens.weight[q].float().mean(0)*math.sqrt(len(q)) for q in pieces]).to(BF)
  self.ports=EventIO(init)
  self.mode(False)
 def mode(self,train):
  self.core.train(train)
  for mod in self.linears:mod.chunk_gated_delta_rule=self.infer
  self.training=train
  self.ports.train(train)
 @lru_cache(None)
 def geometry(self,B):
  grid=torch.tensor([[1,40,40]]*B,device='cuda')
  vis=self.vis
  with torch.no_grad():
   emb=vis.fast_pos_embed_interpolate(grid)
   freq=vis.rot_pos_emb(grid).reshape(B*1600,-1)
   freq=torch.cat((freq,freq),-1)
   return emb,torch.arange(0,(B+1)*1600,1600,device='cuda',dtype=torch.int32),(freq.cos(),freq.sin())
 def vision(self,rgb):
  v=self.vis
  pos,cu,rot=self.geometry(len(rgb))
  x=v.patch_embed(patches(rgb))+pos
  def block(x,bs):
   for blk in bs:x=blk(x,cu_seqlens=cu,position_embeddings=rot)
   return x
  if self.training:
   if not x.requires_grad:x=x.requires_grad_(True)
   for j in range(0,len(v.blocks),3):
    x=checkpoint(block,x,list(v.blocks)[j:j+3],use_reentrant=True,preserve_rng_state=False)
  else:x=block(x,v.blocks)
  return v.merger(x).reshape(len(rgb),400,-1)
 def stack(self,x,pos,cache=None,callback=None):
  rot=self.lm.rotary_emb(x,pos)
  old=cache.length()if cache is not None else 0
  assert old+len(x[0])<=self.L
  mask=self.mask[:,:,old:old+x.shape[1],:old+x.shape[1]]
  def block(x,layer):
   return layer(x,position_embeddings=rot,attention_mask=None if hasattr(layer,'linear_attn') or not old else mask,past_key_values=cache,use_cache=cache is not None)
  for i,layer in enumerate(self.lm.layers):
   if self.training:
    assert cache is None
    x=checkpoint(block,x,layer,use_reentrant=True,preserve_rng_state=False)
   else:x=block(x,layer)
   if callback is not None:callback(i,x)
  return x
 def read(self,y):
  h=self.lm.norm(y)
  if AUX:self.state_logits=F.linear(F.normalize(h.float(),dim=-1)*math.sqrt(h.size(-1)),self.ports.states.float())
  return self.ports.logits(h)
 def __call__(self,rgb,sel,emit=None):
  r=sel[:,0];act=sel[:,1:];ix=torch.arange(len(r),device='cuda')[:,None]
  x=self.lm.embed_tokens(self.ids[r])
  x[ix,self.loc[r,None]+1+torch.arange(400,device='cuda')]=self.vision(rgb)
  slots=self.loc[r,None]+self.m+torch.arange(4,device='cuda')
  # Single-step examples end at query 1. The second action and query slots are both zero padding.
  pair=self.ports.pair(act.clamp_min(0))
  valid=(act>=0).repeat_interleave(2,dim=1)
  x[ix,slots]=pair.masked_fill(~valid[:,:,None],0)
  depths=np.rint(np.linspace(0,len(self.lm.layers)-1,36)).astype(int).tolist()
  def callback(i,v):
   for j,k in enumerate(depths):
    if k==i:emit(j,v,self.types[r],slots[:,::2])
  y=self.stack(x,self.pos[:,r],callback=callback if emit else None)
  return self.read(y[ix,slots[:,1::2]]).masked_fill(self.invalid[r,None],-1e4)
 def prefill(self,r):
  assert not self.training
  n=len(self.pre[r]);mem=Memory()
  self.stack(self.lm.embed_tokens(self.ids[r:r+1,:n]),self.pos[:,r:r+1,:n],mem)
  return mem
 def observe(self,r,mem,v):
  n=len(self.pre[r]);batch=len(v);assert mem.length()==n
  cache=mem.branch(batch)
  x=self.lm.embed_tokens(self.ids[r:r+1,n:n+self.m].expand(batch,-1))
  x[:,1:401]=v
  self.stack(x,self.pos[:,r:r+1,n:n+self.m].expand(-1,batch,-1),cache)
  return cache
 def press(self,r,cache,actions):
  start=cache.length();count=actions.size(1)*2
  assert start>=len(self.pre[r])+self.m and start+count<=len(self.pre[r])+self.m+4
  pos=self.pos[:,r:r+1,start:start+count].expand(-1,len(actions),-1)
  return self.read(self.stack(self.ports.pair(actions),pos,cache)[:,1::2])
 def cached(self,r,mem,v,actions,streaming=True):
  cache=self.observe(r,mem,v)
  if not streaming:return self.press(r,cache,actions)
  return torch.cat([self.press(r,cache,actions[:,j:j+1])for j in range(actions.size(1))],dim=1)

 @torch.no_grad()
 def eval_all(self,rgb,r,n):
  # Equal prefix lengths. Branch per layer to avoid keeping 64 copies of a replicated cache.
  assert not self.training
  bs=len(r);N=36
  act=torch.arange(N,device='cuda')
  a=torch.stack([act//6,act%6],-1).repeat(bs,1)
  answer=self.ports.pair(a)
  x=self.lm.embed_tokens(self.ids[r,:n])
  x[:,n-self.m+1:n-self.m+401]=self.vision(rgb)
  rot=self.lm.rotary_emb(x,self.pos[:,r,:n])
  srot=self.lm.rotary_emb(answer,self.pos[:,r,n:n+4].repeat_interleave(N,dim=1))
  cache=Memory()
  for i,layer in enumerate(self.lm.layers):
   x=layer(x,position_embeddings=rot,attention_mask=None,past_key_values=cache,use_cache=True)
   mem=cache.layers[i]
   cache.layers[i]=SimpleNamespace(**{k:v.repeat_interleave(N,0) for k,v in vars(mem).items()})
   answer=layer(answer,position_embeddings=srot,attention_mask=None if hasattr(layer,'linear_attn') else self.mask[:,:,n:n+4,:n+4],past_key_values=cache,use_cache=True)
   cache.layers[i]=None
   del mem
  z=self.read(answer[:,1::2]).view(bs,N,2,-1).masked_fill(self.invalid[r,None,None],-1e4)
  def to_rows(a):
   a=a.view(bs,6,6,2)
   assert (a[:,:,:,0]==a[:,:,0:1,0]).all()
   return torch.cat([a[:,:,0,0],a[:,:,:,1].flatten(1,2)],1)
  h=(self.state_logits>0).int().view(bs,N,2,NS) if AUX else None
  return to_rows(z.argmax(-1)),torch.stack([to_rows(t)for t in h.unbind(-1)],-1) if AUX else None
