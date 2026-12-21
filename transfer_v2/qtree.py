"""Exactly causal sharing of 42 Qwen action branches. Same train weights and single/pair mix as UMM.
A layer has one visual prefix and a height-four action suffix. No target enters the forward pass.
"""
import torch,math,time
from functools import lru_cache
from types import MethodType
from torch.utils.checkpoint import checkpoint
from qconv import causal
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
N=84
@lru_cache(None)
def geometry(p,device):
 # 6 x [action,event], then 36 x [action,event] each attending its own parent.
 start=torch.arange(p,device=device)
 q=torch.arange(N,device=device)
 mask=torch.zeros((p+N,p+N),device=device,dtype=torch.bool)
 mask[:p,:p]=torch.ones((p,p),device=device,dtype=torch.bool).tril_()
 mask[p:,:p]=True
 mask[p:,p:]=(q[:,None]>=q[None,:])&((q[:,None]//2)==(q[None,:]//2))
 mask[p:,p:p+12]|=(q[:,None]>=12)&((q[:,None]-12)//12==q[None,:12]//2)
 # Depthwise causal convolutions need the three predecessors on this path only.
 previous=[]
 for j in range(42):
  prev=p-2 if j<6 else p+(j-6)//6*2
  previous.extend([p-3 if j<6 else p-1,prev,prev+1,p+j*2,p+j*2+1])
 xindex=torch.cat([start,torch.tensor(previous,device=device)])
 yindex=torch.cat([start,p+q//2*5+3+q%2])
 tree=mask[p:,p:].contiguous()
 return xindex,yindex,mask,tree,tree.float().T.contiguous(),tree.float().tril(-1),q
def tree_conv(x,weight,bias,activation,seq_idx=None):
 i,j,*_=geometry(x.shape[-1]-N,x.device)
 z=x.transpose(1,2).index_select(1,i)
 out=causal(z.transpose(1,2),weight,bias,activation,seq_idx)
 return out.transpose(1,2).index_select(1,j).transpose(1,2)

def branch_output(query,key,value,g,beta,mem,graph):
 _,_,_,tree,tree_t,lower,_=graph
 # Solve z_i=beta_i*(v_i-k_i^T exp(g_i) S_parent) for every branch at once.
 # A has only strict ancestor edges. A^4=0 because each path contains at most four positions.
 q,k,v=[t.transpose(1,2).float()for t in (query,key,value)]
 q=q*((q.square().sum(-1,keepdim=True)+1e-6).rsqrt()*(q.shape[-1]**-.5))
 k=k*(k.square().sum(-1,keepdim=True)+1e-6).rsqrt()
 b=beta.transpose(1,2).unsqueeze(-1).float()
 d=g.transpose(1,2).float()@tree_t
 decay=(d[...,None]-d.unsqueeze(-2)).masked_fill(~tree,-torch.inf).exp()
 state_gain=d.exp().unsqueeze(-1)
 qk=torch.cat([q,k],dim=-2)
 q0,k0=(qk@mem.float()).chunk(2,dim=-2)
 qk_coeff,kk_coeff=(qk@k.transpose(-2,-1)).chunk(2,dim=-2)
 m=kk_coeff*lower*decay*b
 t=b*(v-state_gain*k0)
 u=t
 for _ in range(3):u=t-m@u
 out=q0*state_gain+(qk_coeff*decay)@u
 return out.transpose(1,2).to(query.dtype)
def tree_delta(query,key,value,g,beta,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False,**kw):
 assert not kw and use_qk_l2norm_in_kernel and initial_state is None and not output_final_state
 p=query.size(1)-N
 y,h=chunk_gated_delta_rule(query[:,:p],key[:,:p],value[:,:p],g=g[:,:p],beta=beta[:,:p],initial_state=None,output_final_state=True,use_qk_l2norm_in_kernel=True)
 out=branch_output(query[:,p:],key[:,p:],value[:,p:],g[:,p:],beta[:,p:],h,geometry(p,query.device))
 return torch.cat([y,out],1),None
def switch(job,tree):
 for m in job.linears:
  m.causal_conv1d_fn=tree_conv if tree else causal
  m.chunk_gated_delta_rule=tree_delta if tree else job.infer
def layout(job):
 # Right-align the visible prefix. Zero left padding is masked in ordinary attention.
 # The bias-free linear attention and its causal filter keep the zero initial state on all padded slots.
 p=((max(map(len,job.pre))+job.m+N+15)//16)*16-N
 dev=job.ids.device
 _,_,mask,_,_,_,q=geometry(p,dev)
 lengths=job.loc+job.m
 ii=torch.arange(p,device=dev)[None]-p+lengths[:,None]
 ids=job.ids.gather(1,ii.clamp_min(0))
 seq=lengths[:,None]+q[None]%2+2*(q[None]>=12)
 pos=job.pos.gather(2,torch.cat([ii.clamp_min(0),seq],1)[None].expand(3,-1,-1))
 assert pos.shape[-1]==p+N
 job.pack=p,ids,pos,ii>=0,mask,q
 return job.pack
def tree(job,img,r,controls=None):
 p,ids,pos,keep,mask,q=getattr(job,'pack',None)or layout(job)
 switch(job,True)
 valid=keep[r]
 x=job.lm.embed_tokens(ids[r])
 x=x.masked_fill(~valid[:,:,None],0)
 x[:,p-job.m+1:p-job.m+401]=job.vision(img)
 acts=(torch.arange(42,device=x.device)%6 if controls is None else controls)
 tail=job.ports.pair(acts[None].expand(len(r),-1))
 x=torch.cat([x,tail],1)
 pos=pos[:,r];rot=job.lm.rotary_emb(x,pos)
 attend=mask[None,None].expand(len(r),1,-1,-1).clone()
 attend[:,:,:,:p]&=valid[:,None,None,:]
 # A padded query only attends to its own zero vector. Real tokens can never see padded keys.
 attend.diagonal(dim1=-1,dim2=-2).fill_(True)
 def block(z,l):
  z=z.masked_fill(~torch.cat([valid,valid.new_ones((len(r),N))],dim=1)[:,:,None],0)
  return l(z,position_embeddings=rot,attention_mask=None if hasattr(l,'linear_attn')else attend)
 for layer in job.lm.layers:
  if job.training:x=checkpoint(block,x,layer,use_reentrant=True,preserve_rng_state=False)
  else:x=block(x,layer)
 y=job.read(x[:,p+1::2])
 return y.masked_fill(job.invalid[r,None],-1e4)
