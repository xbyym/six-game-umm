from qmodel import *
import qtree
TREE=os.getenv('QTREE','1')=='1'
from records import Bank,minimum,status
import torch.distributed as dist
from transformers import Qwen3_5ForConditionalGeneration,AutoProcessor
from peft import PeftModel
from paths import savejson
rank=int(os.getenv('LOCAL_RANK','0'))
which='q27'
C=S/TASK
batch=int(os.getenv('QBATCH','12'))
assert batch%2==0
base=os.getenv('QPATH','/tmp/q38_ferry_lora/model')
def msg(*a):
 if not rank:print(time.ctime(),*a,flush=True)
def init(training,folder=None):
 torch.manual_seed(1214)
 proc=AutoProcessor.from_pretrained(base,local_files_only=True)
 core=Qwen3_5ForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=BF,device_map={'':rank},attn_implementation='sdpa')
 core.lm_head=nn.Identity()
 folder=(BASE/'best' if training or TASK=='q0' else local_checkpoint(TASK,'best')) if folder is None else folder
 net=PeftModel.from_pretrained(core,folder,is_trainable=training,autocast_adapter_dtype=False)
 job=Tasks(proc,core)
 job.ports.load(folder);job.mode(training)
 if not training:net.eval();job.ports.requires_grad_(False)
 msg('loaded',folder,job.L,'state',AUX)
 return job,net
def frozen():
 job,net=init(False);job.net=net
 return job
@torch.no_grad()
def evaluate_tree(job,db,dest=None,check=False):
 job.mode(False)
 p=torch.zeros(db.y.shape,dtype=torch.long,device='cuda')
 h=torch.zeros(db.post.shape,dtype=torch.int32,device='cuda') if AUX else None
 size=int(os.getenv('QEVAL','16'))
 start=time.monotonic()
 for j in range(0,len(p),size*6):
  ix=np.arange(j+rank*size,min(len(p),j+(rank+1)*size))
  if not len(ix):continue
  im,r=db.get(ix)
  z=qtree.tree(job,im,r)
  assert z.isfinite().all()
  pred=z.argmax(-1);p[ix]=pred
  if AUX:h[ix]=(job.state_logits>0).int()
  if check and j==0:
   qtree.switch(job,False)
   a=(torch.arange(len(ix),device='cuda')+rank)%6;b=(a+rank+1)%6
   ordinary=job(im,torch.stack([r,a,b],-1)).argmax(-1)
   w=torch.stack([pred.gather(1,k[:,None]).squeeze(1)for k in [a,6+6*a+b]],1)
   cnt=torch.stack([(w==ordinary).sum(),ordinary.new_tensor(ordinary.numel())])
   dist.all_reduce(cnt)
   msg('BF16 packed branches vs sequential matching decisions',cnt.tolist())
   assert cnt[0]>.93*cnt[1]
  if j%(size*6*15)==0:msg('eval',db.split,j,len(p),round(time.monotonic()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2))
 dist.all_reduce(p)
 if AUX:dist.all_reduce(h)
 y=p.cpu().numpy();states=h.cpu().numpy()if AUX else None
 if not rank and dest:np.savez_compressed(dest,events=y,**({'states':states}if AUX else {}))
 job.state_logits=None;qtree.switch(job,False)
 return db.scores(y,states)
@torch.no_grad()
def evaluate(job,db,dest=None,check=False):
 if TREE:return evaluate_tree(job,db,dest,check)
 job.mode(False)
 p=torch.zeros(db.y.shape,dtype=torch.long,device='cuda')
 h=torch.zeros(db.post.shape,dtype=torch.int32,device='cuda') if AUX else None
 size=int(os.getenv('QEVAL','10'))
 lens=np.array([len(t)+job.m for t in job.pre])[db.ri]
 total=0
 for n in sorted(set(lens)):
  ids=np.where(lens==n)[0][rank::6]
  for j in range(0,len(ids),size):
   ix=ids[j:j+size];im,r=db.get(ix)
   pred,states=job.eval_all(im,r,int(n));p[ix]=pred
   if AUX:h[ix]=states
   if check and not total:
    a=torch.arange(len(ix),device='cuda')%6;b=(a+2)%6
    z=job(im,torch.stack([r,a,b],-1)).argmax(-1)
    w=torch.stack([pred.gather(1,k[:,None]).squeeze(1)for k in [a,6+6*a+b]],1)
    cnt=torch.stack([(w==z).sum(),z.new_tensor(z.numel())])
    dist.all_reduce(cnt)
    msg('BF16 cached vs full matching decisions',cnt.tolist())
    assert cnt[0]>.85*cnt[1]
   total+=len(ix)
   if total%200<size:msg('eval',db.split,total)
 dist.all_reduce(p)
 if AUX:dist.all_reduce(h)
 y=p.cpu().numpy();states=h.cpu().numpy()if AUX else None
 if not rank and dest:np.savez_compressed(dest,events=y,**({'states':states}if AUX else {}))
 job.state_logits=None
 return db.scores(y,states)
def pools_for(db):
 pools={}
 for old,byr in enumerate(db.pools):
  for r,ids in byr.items():
   for single in (True,False):
    mask=db.y[ids,:6]>0 if single else db.pos[ids]
    valid=db.y[ids,:6]>=0 if single else db.valid[ids]
    for pos in (0,1):
     j,k=np.where(valid&(mask==pos))
     if not len(j):j,k=np.where(valid)
     assert len(j)
     pools[old,r,single,pos]=np.stack([ids[j],k],1)
 return pools
def draw(db,pools,step):
 rng=np.random.default_rng(1701+step)
 ix=[];labels=[];inputs=[];ai=[]
 singles=set(rng.permutation(batch*6)[:(batch*6)//4])
 for i in range(batch*6):
  old,r,_=db.choices(rng,i,step)
  single=i in singles
  pool=pools[old,r,single,rng.integers(2)]
  j,k=pool[rng.integers(len(pool))]
  a,b=(k,-1) if single else divmod(k,6)
  ix.append(j);inputs.append([r,a,b]);labels.append([db.y[j,a],-100 if single else db.y[j,6+k]])
  ai.append([a,a if single else 6+k])
 sl=slice(rank*batch,(rank+1)*batch)
 valid=torch.tensor(labels[sl],device='cuda',dtype=torch.long)
 z=[db.get(ix[sl])[0],torch.tensor(inputs[sl],device='cuda'),valid]
 if AUX:
  idx=(np.asarray(ix[sl])[:,None],np.asarray(ai[sl]))
  st=torch.tensor(db.post[idx],device='cuda',dtype=torch.float32)
  ch=torch.tensor(db.change[idx],device='cuda',dtype=torch.bool)
  m=(st>=0)&(valid>=0)[:,:,None]
  # Balanced updated vs maintained state, globally normalized over legal targets only.
  wt=torch.stack([m&ch,m&~ch]).float()
  cnt=wt.sum((1,2));dist.all_reduce(cnt)
  wt=(wt/cnt[:,None,None].clamp_min(1)).sum(0)*6/(cnt>0).sum().clamp_min(1)
  z.extend([st.clamp_min_(0),wt])
 return z
def save(net,job,step,score):
 net.save_pretrained(C/'best',save_embedding_layers=False)
 job.ports.save(C/'best')
 savejson(dict(step=step,score=score),C/'best.json')
def train():
 torch.cuda.set_device(rank);torch.set_num_threads(2)
 from datetime import timedelta
 dist.init_process_group('nccl',timeout=timedelta(minutes=90));assert dist.get_world_size()==6
 C.mkdir(exist_ok=True)
 db=Bank('mix');pools=None if TREE else pools_for(db)
 dev={'AB':Bank('dev'),'old':Bank('val')}
 adapt=os.getenv('WORLD3D')=='1'
 parent=BASE/'best'
 if adapt:
  import hashlib
  assert TREE and TASK in ('q','qs') and batch==8
  origin=Path(os.getenv('TRANSFER_FROM',os.environ['SAVE2']))
  parent=origin/TASK/'best'
  assert parent.is_dir()and parent.resolve()!=(C/'best').resolve()
  cert=json.loads((origin/TASK/'weights.json').read_text())
  assert cert['selected']==json.loads((origin/TASK/'done.json').read_text())['selected']
  for rel,item in cert['files'].items():
   file=origin/TASK/rel
   assert file.stat().st_size==item['bytes']
   if rank==0:assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
  if not rank:savejson(dict(parent=str(parent),weights=cert),C/'origin.json')
  dist.barrier()
 job,net=init(True,parent)
 params=[(k,p)for k,p in net.named_parameters()if p.requires_grad]
 assert all('lora_' in k for k,p in params)
 for stack in [job.vis.blocks,job.lm.layers]:
  assert all(any(p.requires_grad for p in l.parameters())for l in stack)
 params+=list(job.ports.named_parameters())
 flat=torch.cat([p.detach().flatten().to(BF)for k,p in params])
 dist.broadcast(flat,0)
 i=0
 for k,p in params:p.data=flat[i:i+p.numel()].view_as(p);i+=p.numel()
 master=nn.Parameter(flat.float())
 opt=torch.optim.AdamW([master],lr=4e-5,weight_decay=.01,betas=(.9,.95),eps=1e-8,fused=True)
 msg('per GPU',batch,'global',batch*6,'params',i,'layers',len(job.vis.blocks),len(job.lm.layers))
 best=-1;start=0;beststep=0
 if (C/'resume.pt').exists():
  ck=torch.load(C/'resume.pt',map_location='cpu',weights_only=True)
  assert ck['batch']==batch and ck.get('tree',False)==TREE
  opt.load_state_dict(ck['opt']);master.data.copy_(ck['master']);flat.copy_(master.detach());best=ck['best'];start=ck['step'];beststep=ck['beststep'];del ck
 def checkpoint(step):
  if not rank:
   torch.save(dict(master=master.detach().cpu(),opt=opt.state_dict(),best=best,beststep=beststep,step=step,batch=batch,tree=TREE),C/'resume.new');(C/'resume.new').replace(C/'resume.pt')
 limit=int(os.getenv('QMAXSTEPS','500')) if adapt else json.load(open(S/'q'/'done.json'))['selected'] if AUX else int(os.getenv('QMAXSTEPS','5000'))
 if adapt:assert limit>0 and limit%500==0
 config=dict(tree=TREE,batch_per_rank=batch,global_images=batch*6,seed=1214 if TREE else 1701,branches_per_image=42 if TREE else 1,first_weight=.25,pair_weight=.75,old=.25,parent=str(parent),lr=4e-5,all_language=len(job.lm.layers),all_vision=len(job.vis.blocks),version='v2',lora_rank=16)
 if AUX and not adapt:assert config==json.load(open(S/'q'/'config.json'))
 if adapt:config.update(adaptation=True,steps=limit,auxiliary_state=AUX,source='mixed 3D + old replay')
 if not rank:savejson(config,C/'config.json')
 msg('train',config,'limit',limit)
 if adapt and not start:
  with torch.random.fork_rng(devices=[rank]):
   d={k:evaluate(job,b) for k,b in dev.items()}
   msg('before 3D updates',TASK,round(minimum(d),5),status(d))
   if not rank:savejson(d,C/'val-0.json')
   if os.getenv('REAL_STAGE')=='1':
    zero=evaluate(job,Bank('blind'),C/'before-blind.npz')
    if not rank:savejson(zero,C/'before-blind.json')
 for step in range(start+1,limit+1):
  begin=time.monotonic()
  net.train();job.mode(True)
  if TREE:
   ix=db.order(step,rank,count=batch)
   im,r=db.get(ix)
   if step==start+1:
    job.mode(False)
    with torch.no_grad():
     acts=torch.arange(42,device='cuda')%6
     a=r[:2].new_tensor([0,4]);b=(a+1)%6
     probe=torch.stack([r[:2],a,b],1)
     ordinary=job(im[:2],probe)
     probe[:,2]=-1
     assert (ordinary[:,0]-job(im[:2],probe)[:,0]).abs().max().item()==0
     z0=qtree.tree(job,im[:2],r[:2])
     acts[6:]=(acts[6:]+1)%6
     z1=qtree.tree(job,im[:2],r[:2],controls=acts)
     delta=float((z1[:,:6]-z0[:,:6]).abs().max())
     assert delta==0,delta
     sel=z0[torch.arange(2,device='cuda')[:,None],torch.stack([a,6+a*6+b],1)]
     valid=ordinary>-9999
     msg('causality max error',delta,'pretrain sequential logit RMS',float(ordinary[valid].square().mean().sqrt()),'difference RMS',float((sel[valid]-ordinary[valid]).square().mean().sqrt()))
    job.mode(True)
   y=torch.tensor(db.y[ix],device='cuda',dtype=torch.long)
   wt=torch.tensor(db.w[ix],device='cuda')
   z=qtree.tree(job,im,r)
   sl=0.
   loss=(F.cross_entropy(z.transpose(1,2),y,reduction='none')*wt).sum()/batch
   if AUX:
    st=torch.tensor(db.post[ix],device='cuda',dtype=torch.float32)
    weights=torch.tensor(db.sw[ix],device='cuda')
    sl=(F.binary_cross_entropy_with_logits(job.state_logits,st.clamp_min(0),reduction='none')*weights).sum()/batch/.75
    loss=loss+.5*sl
  else:
   im,sel,y,*aux=draw(db,pools,step)
   if step==start+1:
    job.mode(False)
    with torch.no_grad():
     probe=sel[:2].clone();probe[:,2]=-1
     solo=job(im[:2],probe)[:,0]
     probe[:,2]=2
     pair=job(im[:2],probe)[:,0]
     diff=float((solo-pair).abs().max())
     msg('first action isolation',diff)
     assert diff<1e-4
    job.mode(True)
   z=job(im,sel);sl=0.
   loss=(F.cross_entropy(z.transpose(1,2),y,reduction='none').sum(1)/(y>=0).sum(1)).mean()
   if AUX:
    st,wt=aux
    sl=(F.binary_cross_entropy_with_logits(job.state_logits,st,reduction='none')*wt).sum()
    loss=loss+.5*sl
  loss.backward()
  grad=torch.cat([p.grad.reshape(-1) for k,p in params])
  for k,p in params:p.grad=None
  dist.all_reduce(grad);master.grad=grad.float()/6
  gn=nn.utils.clip_grad_norm_([master],1.)
  if not gn.isfinite():
   msg("Nonfinite",gn,loss,grad.abs().max(),z.abs().max(),int((~grad.isfinite()).sum()))
   startbad=0
   for name,param in params:
    g=grad[startbad:startbad+param.numel()];startbad+=param.numel()
    if not g.isfinite().all() or g.abs().max()>1e12:msg("bad",name,g.abs().max().item())
   raise FloatingPointError("nonfinite gradients")
  opt.param_groups[0]['lr']=4e-5*min(1,step/50)*(.1+.9*(1+math.cos(math.pi*step/5000))/2)
  opt.step();opt.zero_grad(set_to_none=True);flat.copy_(master.detach())
  if step<=start+4 or step%10==0:
   dist.all_reduce(loss.detach())
   msg(TASK,step,round(loss.item()/6,5),round(float(sl),5),round(gn.item(),3),round(time.monotonic()-begin,3),round(torch.cuda.max_memory_allocated()/1e9,2))
  if step%500:
   if step%100==0:checkpoint(step)
   continue
  torch.cuda.empty_cache()
  d={k:evaluate(job,b,check=k=='AB' and step==500) for k,b in dev.items()};score=minimum(d)
  msg('val',step,round(score,5),status(d))
  if not rank:savejson(d,C/f'val-{step}.json')
  if score>best or (AUX and step==limit):
   best=score;beststep=step
   if not rank:save(net,job,step,score)
  checkpoint(step)
  dist.barrier()
  if not AUX and score>=.95:break
 else:step=limit
 if beststep!=step:
  from peft import set_peft_model_state_dict
  set_peft_model_state_dict(net,load_file(str(C/'best/adapter_model.safetensors')))
  job.ports.load(C/'best')
 result={k:evaluate(job,Bank(k),C/(k+'.npz'))for k in ['blind','test']}
 if not rank:
  savejson(dict(selected=beststep,updates=step,best=best,test=result),C/'done.json')
  msg('finished',TASK,beststep,status(result))
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':train()
