import umm_swan
import fix_fla
import checkfla;checkfla.check()
import os
if os.environ.get("AUGMENT_ANGLES")=="1":
 import angles
 angles.add()
from problem import *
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
dest=Path(os.getenv('CODE','m4'));ck=root/dest;ck.mkdir(exist_ok=True)
BS=int(os.getenv('BS','3'));N=int(os.getenv('N','2000'))
def log(*z):
 if rank==0:print(*z,flush=True)
def encoder():
 core.lm_head=torch.nn.Identity()
 conf=LoraConfig(r=64,lora_alpha=128,target_modules='all-linear',bias='none',lora_dropout=0.)
 from peft import PeftModel
 net=PeftModel.from_pretrained(core,os.environ.get('ADAPTER','../diverse/all64/adapter'),is_trainable=True,local_files_only=True).to(device)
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
class Input:
 def __init__(self):
  self.grid=torch.tensor([[1,80,80]],device=device)
  pre=tok.encode('<|im_start|>user\n<|vision_start|>',add_special_tokens=False);self.start=len(pre)
  self.ix={};self.target=generate()
  self.mov=torch.tensor([[j in r['move'] for j in (1,2,3)]for r in allrows],device=device)
  self.train=torch.where(torch.arange(1,72,device=device)%4!=2)[0];self.test=torch.tensor(HOLD-1,device=device)
  self.pics=[];alltext=[];self.scene=[]
  # Only tokens, indices and rotary positions are static. The entire network is recomputed.
  for i,ss in enumerate(scenes):
   im=Image.open(imgfile(ss[0]['scene'])).convert('RGB').resize((1280,1280),Image.Resampling.BICUBIC)
   pix=torch.from_numpy(np.array(im)).cuda().float().permute(2,0,1)/127.5-1
   pix=pix.reshape(3,40,2,16,40,2,16).permute(1,4,2,5,0,3,6)
   self.pics.append(pix.unsqueeze(5).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16())
   for r in ss:
    for v,txt in enumerate(r['texts']):
     suf='<|vision_end|>\n'+txt+'<|im_end|>\n<|im_start|>assistant\n'
     seq=pre+[core.config.image_token_id]*1600+tok.encode(suf,add_special_tokens=False)
     oi=[]
     for j,o in enumerate(r['objects']):
      seq+=tok.encode(f'{j+1} {o}',add_special_tokens=False);oi.append(len(seq)-1);seq+=tok.encode('\n',add_special_tokens=False)
     self.ix[r['id'],v]=len(alltext);self.scene.append(i)
     alltext.append((torch.tensor(seq),oi))
  L=max(len(t[0])for t in alltext)
  a=torch.stack([F.pad(t[0],(0,L-len(t[0])))for t in alltext])
  self.tokens=a.cuda();self.oi=torch.tensor([t[1] for t in alltext],device=device);self.lens=torch.tensor([len(t[0])for t in alltext],device=device)
  # All examples have the same image first. Positions after the image are sequential.
  pos,_=base.get_rope_index(a[:1],(a[:1]==core.config.image_token_id).long(),self.grid.cpu())
  assert pos[0,0,-1]==pos.max()
  ext=pos.max()+1+torch.arange(213)
  self.positions=torch.cat([pos,ext[None,None].expand(3,1,-1)],-1).cuda()
  self.rot=lm.rotary_emb(self.pics[0],self.positions)
  self.time=torch.arange(213,device=device)
  ang=torch.arange(1,72,device=device)[:,None]/72*torch.logspace(-.3,1.08,1280,device=device)*6.2831853
  self.tc=torch.cat([ang.sin(),ang.cos()],1)
  print('inputs',self.tokens.shape,time.ctime())
 def vis(self,i):
  enc=base.visual(self.pics[i],grid_thw=self.grid)
  patch=unpack(enc.last_hidden_state)
  return enc.pooler_output.view(1,1600,-1),patch
 def calc(self,vis,ii):
  B=len(ii);r=torch.arange(B,device=device)[:,None]
  E=lm.embed_tokens(self.tokens[ii]);S=self.start
  x=torch.cat([E[:,:S],vis[0].expand(B,-1,-1),E[:,S+1600:]],1)
  rot=tuple(t[:,:x.size(1)].expand(B,-1,-1) for t in self.rot)
  for j,block in enumerate(lm.layers[:-1]):
   def run(x,b=block):
    return b(x,position_embeddings=rot,attention_mask=None,use_cache=False)
   x=run(x)
  h=x[r,self.oi[ii]].float()
  z=h[:,None]+self.tc[None,:,None]*h.square().mean(-1,keepdim=True).sqrt()[:,None]*.40
  off=self.lens[ii,None]+self.time[None]
  x=F.pad(x,(0,0,0,213))
  x[r,off]=z.flatten(1,2).to(x.dtype)
  fullrot=tuple(t.expand(B,-1,-1)for t in self.rot)
  y=lm.layers[-1](x,position_embeddings=fullrot,attention_mask=None,use_cache=False)
  key=vis[1][...,:1024].float()
  key=F.normalize(key-key.mean(1,keepdim=True),dim=-1)
  q=F.normalize(y[r,off,:1024].float(),dim=-1)
  if not net.training:self.q=q;self.key=key
  return (torch.bmm(q,key.expand(B,-1,-1).transpose(1,2))*32-5.5).view(B,71,3,6400)
data=Input()
log('training inputs ready',time.ctime())
pool=trainpairs(); byscene={}
for key,v in pool:
 ii=data.ix[key,v];byscene.setdefault(data.scene[ii],[]).append((ii,items[key]))
rng=np.random.default_rng(int(os.environ.get("SEED",30419))+rank)
def batches():
 keys=list(byscene)
 w=np.array([len(byscene[k])for k in keys])
 plan=rng.choice(keys,size=N,p=w/w.sum())
 b=np.array([rng.choice(byscene[i],size=BS,replace=False)for i in plan])
 return plan,torch.tensor(b,device=device)
plan,ab=batches()
opt=torch.optim.AdamW(list(params.values()),lr=1.e-4,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-flight80-full', dict(architecture='Qwen3.5-4B',dataset='flight80',steps=N,batch_per_gpu=BS,run=dest.name,peak_lr=float(os.getenv('LR','.00006'))))
# Use a single flattened communication buffer.
for p in params.values():dist.broadcast(p.data,0)
ev=evalsets()
@torch.no_grad()
def evaluate(j,full):
 net.eval()
 if full:subs=ev
 else:subs={k:(a[::max(1,len(a)//24)][:24] if len(a)>24 else a)for k,a in ev.items()if k in ['orig','orig_rewrite','c_new','c_seen','seen','combo','novel','fit','pair','new','angle_test','angle_train']}
 keys=list(dict.fromkeys((x,v)for a in subs.values()for x,v,_ in a))
 idx={k:i for i,k in enumerate(keys)}
 y=torch.zeros((len(keys),18,6400),device=device,dtype=torch.uint8)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for sc in range(rank,len(scenes),2):
   pos=[i for i,k in enumerate(keys) if data.scene[data.ix[k]]==sc]
   if not pos:continue
   vis=data.vis(sc)
   feats=[]
   for t in range(0,len(pos),10):
    sel=pos[t:t+10];ii=torch.tensor([data.ix[keys[i]] for i in sel],device=device)
    z=data.calc(vis,ii)[:,data.test]
    y[sel]=ids(z)
    if full and sc>=31:
     for l,index in enumerate(sel):
      k,v=keys[index]
      if v==0 and k.startswith('f'):
       feats.append((k,z[l].float().half().cpu().numpy()))
       feats.append(("q"+k,data.q[l].view(71,3,-1)[data.test].half().cpu().numpy()))
   if feats:
    folder=ck/f'latent{j}';folder.mkdir(exist_ok=True)
    np.savez(folder/f'{sc-31:02d}.npz',key=data.key[0].half().cpu().numpy(),**dict(feats))
 dist.all_reduce(y)
 if not rank:
  scores={}
  for label,trip in subs.items():
   vals=[];birds=[];anchors=[]
   for t in range(0,len(trip),32):
    rr=trip[t:t+32]
    tr=torch.tensor([items[k]for x,v,k in rr],device=device)
    gt=data.target[tr[:,None],data.test[None]+1]>=.5
    pred=masks(y[[idx[x,v]for x,v,k in rr]])
    m=iou(pred,gt)
    vals.append(m.masked_fill(~data.mov[tr,None],torch.nan))
    if label.split('_')[0]in ['new','pair','fit','angle']:
     birds.append(m[:,:,0]);anchors.append(m[:,:,1:])
   scores[label]=round(float(torch.cat(vals).nanmean())*100,3)
   if birds:
    scores[label+'_bird']=round(float(torch.cat(birds).nanmean())*100,3)
    scores[label+'_landmarks']=round(float(torch.cat(anchors).nanmean())*100,3)
  if 'angle_test' in subs:
   arr=subs['angle_test']
   tr=torch.tensor([items[k]for x,v,k in arr],device=device)
   shift_sign=torch.tensor([-allrows[items[k]]['c'] for x,v,k in arr],device=device)
   init=data.target[tr,0,1:]>=.5
   def shift(c):
    return (c*(torch.arange(6400,device=device)%80)).sum(-1)/c.sum(-1).clamp(min=1)
   for what,u in [('pred',masks(y[[idx[x,v]for x,v,k in arr]])[:,-1,1:]),('gt',data.target[tr,70,1:]>=.5)]:
    scores['angle_shift_'+what]=round(float(((shift(u)-shift(init)).mean(1)*shift_sign).mean()),3)
  if full:
   np.savez_compressed(ck/f'step{j}.npz',pred=y.view(-1,18,80,80).cpu().numpy(),key=np.array([x+'#'+str(v)for x,v in keys]))
  print('EVAL',j,scores,round(time.monotonic()-start,1),time.ctime(),flush=True)
  umm_swan.log(j, scores, 'Eval/full' if full else 'Eval/quick')
  with (dest/'history.jsonl').open('a') as f:print(json.dumps(dict(step=j,full=full,data=scores)),file=f)
 net.train()
def save(j):
 if rank:return
 path=ck/f'ckpt{j}.pt'
 torch.save(dict(step=j,model={k:p.detach().cpu()for k,p in params.items()},optimizer=opt.state_dict()),path.with_suffix('.tmp'))
 os.replace(path.with_suffix('.tmp'),path)
 if j==N:
  net.save_pretrained(dest/'adapter',save_embedding_layers=False,safe_serialization=True)
def load_latest():
 seq=sorted(ck.glob('ckpt*.pt'),key=lambda p:int(p.stem[4:]))
 if not seq:return 0
 state=torch.load(seq[-1],map_location='cpu',weights_only=True)
 for k,p in params.items():p.data.copy_(state['model'][k])
 opt.load_state_dict(state['optimizer']);return state['step']
resume=load_latest()
start=time.monotonic()
log('start',time.ctime(),BS,N,resume)
for j in range(resume+1,N+1):
 opt.zero_grad(set_to_none=True)
 lr=float(os.getenv('LR','0.00006'))*min(1,j/60)*(.1+.9*min(1,(N-j)/(N*.3)))
 opt.param_groups[0]['lr']=lr
 ii,t=ab[j-1].unbind(1)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  vis=data.vis(plan[j-1])
  z=data.calc(vis,ii)[:,data.train]
 y=data.target[t[:,None],data.train[None]+1].float()
 p=z.sigmoid()
 loss=F.binary_cross_entropy_with_logits(z,y)+(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)).mean()
 loss.backward()
 grads=[p.grad for p in params.values()]
 assert all(g is not None for g in grads)
 fused=torch._utils._flatten_dense_tensors(grads)
 dist.all_reduce(fused,op=dist.ReduceOp.AVG)
 torch._foreach_copy_(grads,torch._utils._unflatten_dense_tensors(fused,grads))
 del fused,grads
 if j==2:
  check={k:float(g)for k,g in zip(params,torch.stack([p.grad.float().norm()for p in params.values()]).cpu().tolist())}
  log('nonzero gradient',sum(v>0 for v in check.values()),len(check))
  if rank==0:(dest/'grads.json').write_text(json.dumps(check,indent=1))
 norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,foreach=True,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j in [1,2,5,10]or j%25==0:log(j,round(float(loss),4),round(float(norm),5),round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
 if j%100==0:evaluate(j,j==N or (j==600 and dest.name=="m4"))
 if j%200==0 or j==N:save(j)
dist.barrier();dist.destroy_process_group()
