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
NF=60
grid=torch.tensor([[1,80,80]],device=device)
steps=[]
suffix=[]
for t in range(NF):
 suffix+=enc(str(t)+'帧')
 steps.append(len(suffix)-1)
@lru_cache(None)
def instruction(sentences):
 ids=[prefix+[core.config.image_token_id]*1600+enc('<|vision_end|>'+s+'按时间给出被点名者的轮廓。<|im_end|>\n<|im_start|>assistant\n')+suffix for s in sentences]
 assert len(set(map(len,ids)))==1
 aa=torch.tensor(ids)
 pos,_=base.get_rope_index(aa,(aa==core.config.image_token_id).long(),grid.cpu().expand(len(aa),-1))
 return aa.cuda(),lm.rotary_emb(torch.empty(1,dtype=torch.bfloat16,device=device),pos.cuda())
def predict(im,sentences):
 ids,rot=instruction(sentences)
 B=len(im)
 pix=F.interpolate(im.permute(0,3,1,2).float()/127.5-1,(1280,1280),mode='bicubic',align_corners=False).clamp(-1,1)
 pix=pix.reshape(B,3,40,2,16,40,2,16).permute(0,2,5,3,6,1,4,7)
 ix=pix.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
 a=base.visual(ix,grid_thw=grid.expand(B,-1).contiguous())
 key=a.last_hidden_state.reshape(B,40,40,2,2,-1).permute(0,1,3,2,4,5).reshape(B,6400,1024).float()
 key=F.normalize(key-key.mean(1,keepdim=True),dim=-1)
 x=lm.embed_tokens(ids)
 x=torch.cat([x[:,:S],a.pooler_output.reshape(B,1600,-1).repeat_interleave(2,dim=0),x[:,S+1600:]],1)
 for block in lm.layers:
  x=block(x,position_embeddings=rot,attention_mask=None,use_cache=False)
 q=F.normalize(x[:,[j-len(suffix) for j in steps],:1024].float(),dim=-1)
 return (torch.bmm(q.reshape(B,-1,1024),key.transpose(1,2)).float()*32).reshape(B,2,NF,80,80)-5.5
def objective(z,y):
 ce=F.binary_cross_entropy_with_logits(z,y)
 p=z.sigmoid()
 dice=1-((2*(p*y).sum((-1,-2))+1)/((p+y).sum((-1,-2))+1)).mean()
 return ce+dice
def iou(pred,g):
 return 100*(pred&g).sum((-1,-2))/(pred|g).sum((-1,-2)).clip(min=1)
rows=records()
X=[];Y=[]
for r in rows:
 data=load(r['i']);X.append(data['rgb'][0,0]);ids=data['ids']
 Y.append(ids==np.array([2,3])[:,None,None,None])
X=torch.as_tensor(np.array(X),device=device)
Y=F.interpolate(torch.as_tensor(np.array(Y),device=device).float().flatten(0,2)[:,None],(80,80),mode='area').view(len(X),2,NF,80,80)
def run(batch,variant=0):
 texts=tuple(prompt(c,variant)for i in batch for c in rows[i]['colors'])
 with torch.autocast('cuda',dtype=torch.bfloat16):return predict(X[batch],texts)
def calc(p,t):
 correct=iou(p,t)
 w=iou(p[:,:,:10],t[:,::-1,:10])
 chosen=correct[:,:,:10].mean(-1)>w.mean(-1)
 return dict(iou=round(float(correct.mean()),2),begin=round(float(correct[:,:,:10].mean()),2),end=round(float(correct[:,:,-8:].mean()),2),choose=round(float(chosen.mean()),4),pairs=int(chosen.all(1).sum()),n=len(t))
@torch.no_grad()
def test(ids,j,full=False,variant=0):
 net.eval()
 z=[]
 for k in range(0,len(ids),3):
  z.append((run(ids[k:k+3],variant)>=0).cpu().numpy())
 p=np.concatenate(z);t=(Y[ids]>.49).cpu().numpy()
 d={}
 for label,a,b in [('train',0,32),('layout',32,40),('actors',40,48)]:
  sel=(np.array(ids)>=a)&(np.array(ids)<b)
  if sel.sum():d[label]=calc(p[sel],t[sel])
 print('EVAL',j,variant,d,time.ctime(),flush=True)
 umm_swan.log(j, d, f'Eval/variant_{variant}/'+('full' if full else 'quick'))
 with (out/'qwen.jsonl').open('a') as f:print(json.dumps(dict(step=j,variant=variant,metrics=d)),file=f)
 np.savez_compressed(out/f'masks_{variant}.npz',pred=p,gt=t,ids=ids,step=j)
 net.train();return d
rng=np.random.default_rng(214)
opt=torch.optim.AdamW(list(params.values()),lr=3e-5,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-clap-training', dict(architecture='Qwen3.5-4B',dataset='clap',steps=1200,batch=1,peak_lr=6e-5))
pool=[];bs=1
print('ready',time.ctime(),flush=True)
for j in range(1,1201):
 if len(pool)<bs:pool+=rng.permutation(32).tolist()
 batch=pool[:bs];del pool[:bs]
 opt.zero_grad(set_to_none=True)
 opt.param_groups[0]['lr']=6e-5*min(j/15,1)*max(.35,min(1.,400/j))
 z=run(batch,int(rng.integers(0,2)))
 loss=objective(z,Y[batch]);loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,foreach=True,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j<=3 or j%25==0:log(j,round(float(loss),4),round(float(norm),3),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
 if j%100==0:
  d=test(list(range(40)),j)
  net.save_pretrained(out/'weights'/'qwen',save_embedding_layers=False,safe_serialization=True)
  if (d['train']['pairs']==32 and d['layout']['pairs']==8 and d['layout']['iou']>=60 and d['train']['iou']>=65) or (R/'evaluate').exists()or j==1200:
   d=test(list(range(48)),j,True)
   if d['train']['pairs']==32 and d['layout']['pairs']==8 and d['train']['iou']>=60:
    (R/'pass').write_text(str(j))
   test(list(range(32,48)),j,True,1);test(list(range(32,48)),j,True,2)
   break
dist.destroy_process_group()
