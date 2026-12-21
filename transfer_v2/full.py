from paths import *
from blocks import *
import numpy as np
from tokenizers import Tokenizer
import torch.distributed as dist
D=Path(os.environ['D'])/'data'
R=Path(os.environ['R'])
V=json.load(open(D/'vocabulary.json'))
A=list(V['actions']);G=list(V['games']);E=[g+'.'+e for g in G for e in V['events'][g]]
RULES=sum((V['rules'][g] for g in G),[])
BF=torch.bfloat16
def say(*args):
 if int(os.environ.get('LOCAL_RANK',0))==0:
  log(*args)
  with open(R/'logs/progress.log','a') as f:print(time.strftime('%F %T'),*args,file=f)
def norm(self,x):
 from flash_attn.ops.triton.layer_norm import rms_norm_fn
 return rms_norm_fn(x,self.weight,None,eps=1e-6)
def attention(self,x,cu_seqlens,rotary_pos_emb=None,position_embeddings=None):
 from modeling.vit.qwen2_5_vl_vit import flash_attn_varlen_func,apply_rotary_pos_emb_flashatt
 q,k,v=self.qkv(x).view(len(x),3,self.num_heads,-1).unbind(1)
 q,k=apply_rotary_pos_emb_flashatt(q[None],k[None],*position_embeddings)
 return self.proj(flash_attn_varlen_func(q[0],k[0],v,cu_seqlens,cu_seqlens,self.maxlen,self.maxlen).reshape(len(x),-1))
