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
T=4
text=prefix+[core.config.image_token_id]*1600+enc('<|vision_end|>追踪框中的汽车。条件依次为初始框、车辆相对道路位移和相机窗口位移。向右向下为正。依次给出未来四帧的可见轮廓。<|im_end|>\n<|im_start|>assistant\n1号')
grid=torch.tensor([[1,80,80]],device=device)
aa=torch.tensor([text+[0]*T])
pos,_=base.get_rope_index(aa,(aa==core.config.image_token_id).long(),grid.cpu())
rotary=lm.rotary_emb(torch.empty(1,dtype=torch.bfloat16,device=device),pos.cuda())
yy,xx=torch.meshgrid(*[(torch.arange(40,device=device)+.5)/40]*2,indexing='ij')
xx=xx.flatten();yy=yy.flatten()
freq=2*torch.pi*torch.logspace(-.6,1.23,160,device=device)
depth=int(os.getenv('LAST','3'))
def predict(im,box,car,cam):
 B,M=car.shape[:2]
 pix=F.interpolate(im.permute(0,3,1,2).float()/127.5-1,(1280,1280),mode='bicubic',align_corners=False).clamp(-1,1)
 pix=pix.reshape(B,3,40,2,16,40,2,16).permute(0,2,5,3,6,1,4,7)
 ix=pix.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
 a=base.visual(ix,grid_thw=grid.expand(B,-1).contiguous())
 key=a.last_hidden_state.reshape(B,40,40,2,2,-1).permute(0,1,3,2,4,5).reshape(B,6400,1024).float()
 key=F.normalize(key-key.mean(1,keepdim=True),dim=-1)
 x=lm.embed_tokens(torch.tensor([text],device=device)).expand(B,-1,-1)
 x=torch.cat([x[:,:S],a.pooler_output.reshape(B,1600,-1),x[:,S+1600:]],1)
 rot=tuple(v[:,:len(text)].expand(B,-1,-1)for v in rotary)
 for block in lm.layers[:-depth]:
  x=block(x,position_embeddings=rot,attention_mask=None,use_cache=False)
 bx,by,bw,bh=box.unbind(-1)
 sel=(abs(xx-(bx+bw*.5)[:,None])<=bw[:,None]/2)&(abs(yy-(by+bh*.5)[:,None])<=bh[:,None]/2)
 pool=(F.normalize(sel.float(),p=1,dim=1)[:,None]@x[:,S:S+1600].float()).float().squeeze(1)
 rms=lambda z:z.square().mean(-1,keepdim=True).clamp_min(1e-7).sqrt()
 h=x[:,-1].float()
 h=h+.3*rms(h)*pool/rms(pool)
 coords=torch.cat([box[:,None,None].expand(-1,M,T,-1),car,cam],dim=-1)
 theta=(coords[...,None]*freq).flatten(-2)
 code=torch.cat([theta.sin(),theta.cos()],-1)
 u=h[:,None,None]+.92*rms(h)[:,None,None]*code
 y=torch.cat([x.repeat_interleave(M,dim=0),u.reshape(B*M,T,-1).to(x.dtype)],1)
 for block in lm.layers[-depth:]:
  y=block(y,position_embeddings=tuple(v.expand(B*M,-1,-1) for v in rotary),attention_mask=None,use_cache=False)
 q=F.normalize(y[:,-T:,:1024].reshape(B,M*T,1024).float(),dim=-1)
 raw=(torch.bmm(q,key.transpose(1,2)).float()*32).reshape(B,M,T,80,80)
 if os.environ['CODE']=='relative':
  # Explicit coordinate baseline. Shift dot products equivalently to sampling the key field at x - delta.
  v=(torch.arange(80,device=device)+.5)/40-1
  gridy,gridx=torch.meshgrid(v,v,indexing='ij')
  pos=torch.stack((gridx,gridy),-1)[None]-2*(car-cam).reshape(-1,1,1,2)
  raw=F.grid_sample(raw.view(-1,1,80,80),pos,align_corners=False).view_as(raw)
 return raw-5.5
def run(ids,training=False,rng=None,probe=False):
 tensors=[torch.as_tensor(v,device=device)for v in minibatch(ids,training,rng,probe)]
 with torch.autocast('cuda',dtype=torch.bfloat16):z=predict(*tensors[:4])
 return z,tensors[-1].float()
def objective(z,y):
 ce=F.binary_cross_entropy_with_logits(z,y)
 p=z.sigmoid()
 dice=1-((2*(p*y).sum((-1,-2))+1)/((p+y).sum((-1,-2))+1)).mean()
 return ce+dice
def iou(pred,g):
 return 100*(pred&g).sum((-1,-2))/(pred|g).sum((-1,-2)).clip(min=1)
@torch.no_grad()
def evaluate(ids,label,j,probe=False):
 net.eval();oo=[];gg=[]
 for k in range(0,len(ids),4):
  z,y=run(ids[k:k+4],probe=probe)
  oo.append((z>=0).cpu().numpy());gg.append(y.cpu().numpy()>0)
 o=np.concatenate(oo);g=np.concatenate(gg)
 sc=iou(o[:,:g.shape[1]],g)
 means=np.mean(sc,axis=(0,2))
 stat=dict(step=j,set=label,n=len(ids),avg=round(sc[:,:3].mean(),3),per_mode=means.round(3).tolist(),last=round(sc[:,:3,-1].mean(),3))
 if probe:stat['no_camera_on_half']=round(iou(o[:,4],g[:,1]).mean(),3);stat['no_car_on_half']=round(iou(o[:,5],g[:,1]).mean(),3)
 np.savez_compressed(ck/f'{label}_{j}.npz',ids=ids,pred=o,gt=g,score=sc)
 log('EVAL',stat,time.ctime())
 umm_swan.log(j, stat, f'IoU_pct/{label}')
 with (dest/'metrics.jsonl').open('a')as f:print(json.dumps(stat),file=f)
 net.train()
 return stat
def save(j):
 path=dest/'adapter'
 net.save_pretrained(path,save_embedding_layers=False,safe_serialization=True)
 (dest/'saved').write_text(str(j))
def final(j):
 for group in ('train','dev','test'):evaluate(groups[group],group,j,True)
 (dest/'complete').write_text(str(j))
opt=torch.optim.AdamW(list(params.values()),lr=3e-5,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-follow-training', dict(architecture='Qwen3.5-4B',dataset='follow',steps=N,batch_per_gpu=BS))
rng=np.random.default_rng(24301);pool_ids=[]
log('start',time.ctime(),BS,N)
if os.getenv('EVALONLY'):
 final(int(os.getenv('EVALONLY')))
else:
 evaluate(groups['dev'][:12],'quick',0)
 for j in range(1,N+1):
  if len(pool_ids)<BS:pool_ids+=rng.permutation(groups['train']).tolist()
  batch=pool_ids[:BS];del pool_ids[:BS]
  opt.zero_grad(set_to_none=True)
  opt.param_groups[0]['lr']=float(os.getenv('LR','.00005'))*min(j/30,1)*(.18+.82*min(1,(N-j)/(.34*N)))
  z,g=run(batch,True,rng)
  loss=objective(z,g)
  loss.backward()
  if j==2:log('nonzero gradients',sum(float(p.grad.norm())>0 for p in params.values()if p.grad is not None),len(params))
  norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,foreach=True,error_if_nonfinite=True)
  opt.step()
  if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
  if j<=3 or j%25==0:log(j,round(float(loss),5),round(float(norm),3),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
  if j%100==0:
   vs=evaluate(groups['dev'][:24],'quick',j)
   ts=evaluate(groups['train'][:18],'fit',j)
   if j%200==0: save(j)
   if (j>=200 and vs['avg']>=85. and ts['avg']>=85. and min(vs['per_mode'])>82.) or j==N or (dest/'finish_eval').exists():
    save(j);final(j);break
dist.destroy_process_group()
