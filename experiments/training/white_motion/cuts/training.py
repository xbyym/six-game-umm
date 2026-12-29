import umm_swan
import fix_fla
import checkfla;checkfla.check()
import os
from data import *
from torch.nn import functional as F
import torch
from PIL import Image
from peft import LoraConfig,get_peft_model
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from qconv import causal
import torch.distributed as dist
from datetime import timedelta
import math
from torch.utils.checkpoint import checkpoint
rank=int(os.environ['RANK']);device=torch.device('cuda',rank)
dist.init_process_group('nccl',timeout=timedelta(minutes=35),device_id=device)
torch.set_float32_matmul_precision('high');torch.manual_seed(31415)
dest=Path(os.getenv('CODE','m4'));ck=R/dest;ck.mkdir(exist_ok=True)
BS=int(os.getenv("BS","2"));N=int(os.getenv("N","1200"))
def log(*z):
 if rank==0:print(*z,flush=True)
def encoder():
 core.lm_head=torch.nn.Identity()
 conf=LoraConfig(r=64,lora_alpha=128,target_modules='all-linear',bias='none',lora_dropout=0.)
 from peft import PeftModel
 net=PeftModel.from_pretrained(core,os.environ.get('ADAPTER','../flight80/wide/adapter'),is_trainable=True,local_files_only=True).to(device)
 base=net.get_base_model().model
 for layer in base.language_model.layers:
  if hasattr(layer,'linear_attn'):
   layer.linear_attn.causal_conv1d_fn=causal
   layer.linear_attn.chunk_gated_delta_rule=chunk_gated_delta_rule
 tr={n:p for n,p in net.named_parameters() if p.requires_grad}
 for n,p in tr.items():
  assert 'lora_' in n
  p.data=p.data.float()
 for sub,num in [('visual.blocks',24),('language_model.layers',32),('visual.merger',1)]:
  sel=[k for k in tr if sub+'.' in k]
  assert sel and (num==1 or all(any(f'{sub}.{i}.' in k for k in sel)for i in range(num)))
  log(sub,len(sel)//2,sum(tr[k].numel()for k in sel))
 log('all LoRA matrices',len(tr),'params',sum(p.numel()for p in tr.values()))
 if not rank:(dest/'parameters.json').write_text(json.dumps({k:list(p.shape)for k,p in tr.items()},indent=1))
 return net,base,tr
net,base,params=encoder()
lm=base.language_model
from functools import lru_cache
def enc(txt):return tok.encode(txt,add_special_tokens=False)
prefix=enc('<|im_start|>user\n<|vision_start|>');S=len(prefix)
text=prefix+[core.config.image_token_id]*1600+enc('<|vision_end|>以首帧为背景，按动作控制图恢复当前可见轮廓。骨架对应人物，橙色轴对应容器，蓝色轴对应手臂。输出编号一和二。<|im_end|>\n<|im_start|>assistant\n')
text+=enc('甲')[-1:]+enc('乙')[-1:]
grid=torch.tensor([[1,80,80]],device=device)
aa=torch.tensor([text])
pos,_=base.get_rope_index(aa,(aa==core.config.image_token_id).long(),grid.cpu())
rotary=lm.rotary_emb(torch.empty(1,dtype=torch.bfloat16,device=device),pos.cuda())
def predict(im):
 B=len(im)
 pix=F.interpolate(im.permute(0,3,1,2).float()/127.5-1,(1280,1280),mode='bicubic',align_corners=False).clamp(-1,1)
 pix=pix.reshape(B,3,40,2,16,40,2,16).permute(0,2,5,3,6,1,4,7)
 ix=pix.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
 a=base.visual(ix,grid_thw=grid.expand(B,-1).contiguous())
 key=a.last_hidden_state.reshape(B,40,40,2,2,-1).permute(0,1,3,2,4,5).reshape(B,6400,1024).float()
 key=F.normalize(key-key.mean(1,keepdim=True),dim=-1)
 x=lm.embed_tokens(torch.tensor([text],device=device)).expand(B,-1,-1)
 x=torch.cat([x[:,:S],a.pooler_output.reshape(B,1600,-1),x[:,S+1600:]],1)
 rot=tuple(v[:,:len(text)].expand(B,-1,-1)for v in rotary)
 for block in lm.layers:
  x=block(x,position_embeddings=rot,attention_mask=None,use_cache=False)
 q=F.normalize(x[:,-2:,:1024].float(),dim=-1)
 return (torch.bmm(q,key.transpose(1,2)).float()*32).reshape(B,2,80,80)-5.5
def objective(z,y):
 ce=F.binary_cross_entropy_with_logits(z,y)
 p=z.sigmoid()
 dice=1-((2*(p*y).sum((-1,-2))+1)/((p+y).sum((-1,-2))+1)).mean()
 return ce+dice
def iou(pred,g):
 return 100*(pred&g).sum((-1,-2))/(pred|g).sum((-1,-2)).clip(min=1)
X=[];Y=[];train=[];val=[];kinds=[]
for i,r in enumerate(rows):
 d=get(r['name']);x=d['input'];y=d['label']
 for t in range(60):
  (train if r['train'] else val).append(len(X))
  X.append(x[t]);Y.append(np.pad(y[t],((0,2-y.shape[1]),(0,0),(0,0))))
  kinds.append(y.shape[1])
X=torch.as_tensor(np.array(X),device=device);Y=torch.as_tensor(np.array(Y),device=device)
kinds=torch.as_tensor(kinds,device=device)
def run(a,aug=False):
 im=X[a];gt=Y[a].float()
 if aug and rng.random()<.5:im=im.flip(2);gt=gt.flip(3)
 with torch.autocast('cuda',dtype=torch.bfloat16):z=predict(im)
 return z,gt
@torch.no_grad()
def assess(ids,j,tag,full=False):
 net.eval();scores=[];p=[]
 for i in range(0,len(ids),6):
  a=ids[i:i+6];z,g=run(a);y=z>=0
  score=iou(y,g.bool()).cpu().numpy()
  scores.append(score);p.extend(y.byte().cpu().numpy())
 s=np.concatenate(scores);h=(kinds[ids]==1).cpu().numpy()
 m=[round(float(v.mean()),3) for v in (s[h,0],s[~h,0],s[~h,1])]
 print(j,tag,m,time.ctime(),flush=True)
 with (dest/'metrics.jsonl').open('a')as f:print(json.dumps(dict(step=j,group=tag,person=m[0],object=m[1],arm=m[2])),file=f)
 umm_swan.log(j, dict(person=m[0],object=m[1],arm=m[2]), f'Eval/{tag}/'+('full' if full else 'quick'))
 if full:np.savez_compressed(ck/'masks.npz',pred=np.array(p).reshape(-1,60,2,80,80),scores=s.reshape(-1,60,2),step=j)
 net.train()
 return m
rng=np.random.default_rng(8521);BS=int(os.getenv('MICRO','3'));pool=[]
def quick(ids):return [i for i in ids if i%60 in (11,31,50)]
opt=torch.optim.AdamW(list(params.values()),lr=3e-5,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-cuts-training', dict(architecture='Qwen3.5-4B',dataset='cuts',steps=1500,batch=BS,peak_lr=5e-5))
print('start',time.ctime(),BS,flush=True)
for j in range(1,1501):
 if len(pool)<BS:pool+=rng.permutation(train).tolist()
 a=pool[:BS];del pool[:BS]
 opt.zero_grad(set_to_none=True)
 opt.param_groups[0]['lr']=5e-5*min(j/20,1)*max(.3,min(1,350/j))
 z,g=run(a,True);keep=torch.arange(2,device=device)[None]<kinds[a,None]
 loss=objective(z[keep],g[keep]);loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,foreach=True,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j<=3 or j%25==0:log(j,round(float(loss),5),round(float(norm),3),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
 if j%100==0:
  tr=assess(quick(train),j,'train');va=assess(quick(val),j,'val')
  if min(tr)>=78 and min(va)>=70 or j==1500 or (dest/'finalize').exists():
   net.save_pretrained(out/'weights'/'qwen',save_embedding_layers=False,safe_serialization=True)
   assess(list(range(len(X))),j,'all',True);break
dist.destroy_process_group()
