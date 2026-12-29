import umm_swan
import fix_fla
import checkfla;checkfla.check()
import os
from inputs import *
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
BS=int(os.getenv('BS','3'));N=int(os.getenv('N','1200'))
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
fixed=prefix+[core.config.image_token_id]*1600
L0=1600+256
grid=torch.tensor([[1,80,80]],device=device)
aa=torch.tensor([fixed+enc('<|vision_end|>')+[0]*(L0-len(fixed)-1)])
pos,_=base.get_rope_index(aa,(aa==core.config.image_token_id).long(),grid.cpu())
ext=pos.max()+1+torch.arange(Q)
positions=torch.cat([pos,ext[None,None].expand(3,1,-1)],-1).cuda()
rotary=lm.rotary_emb(torch.empty(1,dtype=torch.bfloat16,device=device),positions)
freq=2*torch.pi*torch.logspace(-.4,1.1,160,device=device)
time_axis=torch.arange(1,T+1,device=device)[None,:,None,None,None]/T
z_axis=torch.arange(L,device=device)[None,None,None,:,None]/L
yy,xx=torch.meshgrid(*[(torch.arange(40,device=device)+.5)/40]*2,indexing='ij')
xx=xx.flatten();yy=yy.flatten()
@lru_cache(12000)
def sequence(desc):
 seq=enc('<|vision_end|>\n'+desc+'<|im_end|>\n<|im_start|>assistant\n');oi=[]
 for j in range(K):
  seq+=enc(f'{j+1}号');oi.append(len(fixed)+len(seq)-1);seq+=enc('\n')
 size=len(seq)+len(fixed);assert size<=L0,size
 return fixed+seq+[0]*(L0-size),oi,size
def vision(r):
 im=Image.open(img(r['scene'],r['start'])).convert('RGB')
 if r['flip']:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
 im=im.resize((1280,1280),Image.Resampling.BICUBIC)
 pix=torch.from_numpy(np.array(im)).cuda().float().permute(2,0,1)/127.5-1
 pix=pix.reshape(3,40,2,16,40,2,16).permute(1,4,2,5,0,3,6)
 ix=pix.unsqueeze(5).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
 a=base.visual(ix,grid_thw=grid)
 key=a.last_hidden_state.reshape(40,40,2,2,-1).permute(0,2,1,3,4).reshape(1,6400,1024).float()
 return a.pooler_output.reshape(1,1600,-1),F.normalize(key-key.mean(1,keepdim=True),dim=-1)
def tensor(rows,key):
 return torch.from_numpy(np.stack([a[key]for a in rows])).cuda()
def moving_grid(logits,tr):
 # Translation commutes with a spatial dot product. Resample the four scores, not 1024 channels.
 # A location x in the output reads first-view features at x - requested_displacement.
 # No first-frame instance mask or future visual features are available to this operation.
 ij=(torch.arange(H,device=logits.device)+.5)/H
 gy,gx=torch.meshgrid(ij,ij,indexing='ij')
 offset=(tr[:,1:]-tr[:,:1]).reshape(-1,1,1,2)
 xy=(torch.stack((gx,gy),-1)[None]-offset)*2-1
 z=logits.view(-1,L,H,H)
 # Zero outside the image refers to a zero similarity, yielding the fixed -5.5 logit.
 return (F.grid_sample(z+5.5,xy,mode='bilinear',padding_mode='zeros',align_corners=False)-5.5).reshape_as(logits)
def predict(rows,vis):
 B=len(rows);r=torch.arange(B,device=device)[:,None]
 tokids,idx,lens=zip(*(sequence(a['desc'])for a in rows))
 ix=torch.tensor(idx,device=device);sz=torch.tensor(lens,device=device)
 x=lm.embed_tokens(torch.tensor(tokids,device=device))
 x=torch.cat([x[:,:S],vis[0].expand(B,-1,-1),x[:,S+1600:]],1)
 rot=tuple(v[:,:L0].expand(B,-1,-1)for v in rotary)
 for block in lm.layers[:-1]:x=block(x,position_embeddings=rot,attention_mask=None,use_cache=False)
 h=x[r,ix].float()
 boxes=tensor(rows,'boxes');tr=tensor(rows,'tracks')
 x0,y0,w,h0=boxes.unbind(-1)
 def within(v,start,sz):return ((v-start[...,None]).abs()<=sz[...,None].clamp_min(.027)/2)
 inside=within(xx,x0+w*.5,w)&within(yy,y0+h0*.5,h0)
 pool=torch.bmm(F.normalize(inside.float(),p=1,dim=-1),x[:,S:S+1600].float()).float()
 rms=lambda u:u.square().mean(-1,keepdim=True).clamp_min(1e-7).sqrt()
 h=h+.3*rms(h)*pool/rms(pool)
 # The descriptor of each requested point enters the last LM layer, never the output pixels.
 shape=(B,T,K,L)
 coords=torch.cat([v.expand(*shape,-1) for v in [tr[:,:1,:,None],boxes[:,None,:,None,2:],tr[:,1:,:,None],time_axis,z_axis]],dim=-1)
 theta=(coords[...,None]*freq).flatten(-2)
 code=torch.cat((theta.sin(),theta.cos()),-1)
 u=h[:,None,:,None,:]+.62*rms(h)[:,None,:,None]*code
 off=sz[:,None]+torch.arange(Q,device=device)
 x=F.pad(x,(0,0,0,Q))
 x[r,off]=u.reshape(B,Q,-1).to(x.dtype)
 y=lm.layers[-1](x,position_embeddings=tuple(v.expand(B,-1,-1)for v in rotary),attention_mask=None,use_cache=False)
 q=F.normalize(y[r,off,:1024].float(),dim=-1)
 logits=torch.bmm(q,vis[1].expand(B,-1,-1).transpose(1,2)).float()*32-5.5
 logits=logits.view(B,T,K,L,6400)
 if os.getenv('MOTION')=='1':logits=moving_grid(logits,tr)
 return logits,q
def targets(rows):
 ids,z=zip(*(example_data(a)for a in rows))
 ids=torch.tensor(np.stack(ids),device=device).flatten(-2)
 z=torch.tensor(np.stack(z),device=device).flatten(-2)
 obj=tensor(rows,'objects')
 valid=obj>0
 inst=(ids[:,:,None,:]==obj[:,None,:,None])&valid[:,None,:,None]
 y=inst[:,:,:,None,:]&(z[:,:,None,None,:]>=torch.arange(L,device=device)[None,None,None,:,None]*64)
 return y.float(),valid,(ids!=255)
def objective(logits,y,valid,ok):
 weight=ok[:,:,None,None,:].float()
 p=logits.sigmoid()*weight
 bce=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*weight).sum(-1)/weight.sum(-1).clamp_min(1)
 dice=1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)
 return (bce+dice).mean((1,3))[valid].mean()
@torch.no_grad()
def evaluate(step,full=False):
 net.eval()
 # Fixed quick set, two shots of six separate validation sequences.
 shots=validshots() if full else [x for x in validshots() if x[0] in ('bike-packing','blackswan','breakdance','car-roundabout','dog','dogs-jump')]
 modes=['real','hold','opposite','swap','end']if full else ['real','hold']
 out=[]
 for i in range(rank,len(shots),dist.get_world_size()):
  rows=[at(*shots[i],ctrl=c)for c in modes]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   vis=vision(rows[0])
   z,q=predict(rows,vis)
  valid=tensor(rows,'objects')>0
  score,cls=z[:,:,:,0].masked_fill(~valid[:,None,:,None],-100).max(2)
  ids=torch.where(score>=0,cls+1,0).byte()
  inst=(torch.arange(K,device=device)[None,None,:,None]==cls[:,:,None])&(score[:,:,None]>=0)
  layers=(z[:,:,:,1:]>0).sum(3)
  dep=(inst*(1+layers)).sum(2).byte()
  if full:
   p=ck/'latents';p.mkdir(exist_ok=True)
   np.savez(p/f'{i:02d}.npz',q=q[0].reshape(T,K,L,1024).half().cpu().numpy(),key=vis[1][0].half().cpu().numpy(),objects=rows[0]['objects'])
  out.append(torch.stack((ids,dep),-2))
 pack=torch.stack(out)
 gather=[torch.empty_like(pack)for _ in range(dist.get_world_size())]
 dist.all_gather(gather,pack)
 if rank==0:
  a=torch.stack(gather,1).reshape(len(shots),len(modes),T,2,H,H).cpu().numpy()
  saved=ck/f'val{step}.npz'
  np.savez_compressed(saved,pred=a,modes=modes,shots=np.array(shots))
  stats={}
  for j,m in enumerate(modes):
   vals=[]
   for ii,x in enumerate(shots):
    r=at(*x);gt,_=example_data(r)
    for label,oid in enumerate(r['objects'],1):
     if not oid:continue
     p=(a[ii,j,:,0]==label)&(gt!=255);g=gt==oid
     union=(p|g).sum((1,2))
     vals.extend(((p&g).sum((1,2))/np.maximum(union,1))[union>0])
   stats[m]=round(float(np.mean(vals))*100,3)
  with open(dest/'history.jsonl','a')as f:print(json.dumps(dict(step=step,n=len(shots),iou=stats)),file=f)
  log('EVAL',step,len(shots),stats,time.ctime())
  umm_swan.log(step, stats, 'IoU_pct/full' if full else 'IoU_pct/quick')
 net.train()
opt=torch.optim.AdamW(list(params.values()),lr=3e-5,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-real-training', dict(architecture='Qwen3.5-4B',dataset='real',steps=N,batch_per_gpu=BS,run=dest.name,peak_lr=float(os.getenv('LR','.000045'))))
for p in params.values():dist.broadcast(p.data,0)
def save(j):
 if rank:return
 f=ck/'resume.pt'
 torch.save(dict(step=j,model={k:p.detach().cpu()for k,p in params.items()},optimizer=opt.state_dict()),ck/'resume.tmp')
 os.replace(ck/'resume.tmp',f)
 if j==N:net.save_pretrained(dest/'adapter',save_embedding_layers=False,safe_serialization=True)
resume=0
if (ck/'resume.pt').exists():
 st=torch.load(ck/'resume.pt',map_location='cpu',weights_only=True)
 for k,p in params.items():p.data.copy_(st['model'][k])
 opt.load_state_dict(st['optimizer']);resume=st['step'];del st
train_names=names('train');start=time.monotonic();log('starting',time.ctime(),N,resume)
if os.getenv("MOTION")=="1" and not resume:evaluate(0,True)
for j in range(resume+1,N+1):
 if j==resume+1 or (j-1)%25==0:
  av=[s for s in train_names if s in fresh()]
  if j>300:
   while len(fresh())!=90:time.sleep(5)
   av=train_names
  log('available train',len(av),j,time.ctime())
 rng=np.random.default_rng(int(os.getenv("RSEED","845084"))+j*2+rank)
 s=rng.choice(av).item()
 rows=random_batch(s,rng)
 with (dest/f'batches{rank}.jsonl').open('a')as f:print(json.dumps([j,s,rows[0]['start'],[a['stride']for a in rows],rows[0]['flip'],rows[0]['objects'].tolist()]),file=f)
 opt.zero_grad(set_to_none=True)
 lr=float(os.environ.get('LR','.000045'))*min(1,j/50)*(.1+.9*min(1,(N-j)/(.28*N)))
 opt.param_groups[0]['lr']=lr
 with torch.autocast('cuda',dtype=torch.bfloat16):
  vis=vision(rows[0]);z,q=predict(rows,vis)
 loss=objective(z,*targets(rows))
 loss.backward()
 grads=[p.grad for p in params.values()]
 assert all(g is not None for g in grads)
 fused=torch._utils._flatten_dense_tensors(grads)
 dist.all_reduce(fused,op=dist.ReduceOp.AVG)
 torch._foreach_copy_(grads,torch._utils._unflatten_dense_tensors(fused,grads))
 del fused,grads
 if j==2:log('nonzero grad',int(sum(p.grad.norm()>0 for p in params.values())),len(params))
 norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,foreach=True,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j in [1,2,5,10]or j%25==0:log(j,round(float(loss),5),round(float(norm),5),round(time.monotonic()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
 if j%100==0:evaluate(j,j in (600,N))
 if j%200==0:save(j)
if os.getenv("MOTION")=="1" and N==600:
 from probes import probe
 probe(globals())
dist.barrier();dist.destroy_process_group()
