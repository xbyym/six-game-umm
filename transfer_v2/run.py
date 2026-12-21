from mixed_lance import *
from optim import Shard
import torch.distributed as dist
import math
from records import Bank,B,status,minimum
C=S/TASK
def save(obj,file):
 tmp=file.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(file)
@torch.no_grad()
def evaluate(net,db,rank,dest=None):
 net.eval();p=torch.zeros(db.y.shape,device='cuda',dtype=torch.long)
 aux=torch.zeros(db.post.shape,device='cuda',dtype=torch.int32) if AUX else None
 chunk=2*B
 for j in range(0,len(p),6*chunk):
  ix=np.arange(j+rank*chunk,min(len(p),j+(rank+1)*chunk))
  if not len(ix):continue
  h=net(*db.get(ix),states=AUX)
  if AUX:
   h,s=h;aux[ix]=(s>0).int()
  p[ix]=h.argmax(-1)
 dist.all_reduce(p)
 if AUX:dist.all_reduce(aux)
 y=p.cpu().numpy();states=aux.cpu().numpy()if AUX else None
 if not rank and dest:np.savez_compressed(dest,events=y,**({'states':states}if AUX else {}))
 return db.scores(y,states)
def main(rank):
 torch.manual_seed(1214);torch.set_num_threads(2)
 C.mkdir(parents=True,exist_ok=True)
 train=Bank('mix');dev={'AB':Bank('dev'),'old':Bank('val')}
 three=os.getenv('WORLD3D')=='1'
 if three:
  selection=json.load(open(S/'selection.json'));assert selection['branch']==TASK
  parent=Path(os.environ.get('TRANSFER_FROM',os.environ['SAVE2']))/TASK
  assert parent.resolve()!=C.resolve()
  ck=load(parent/'best.pt')
  assert ck['step']==json.load(open(parent/'done.json'))['selected']
  net=Full();net.load_state_dict(ck['model'],strict=True);del ck
  say('3D UMM initialized from',parent)
  if not rank:savejson(dict(parent=str(parent/'best.pt'),source=selection),C/'origin.json')
 else:net=load_parent(Full())
 opt=Shard(net,rank)
 say(TASK,'3D adaptation' if three else 'parent UMM step 1000',opt.counts,'length',net.L,'state',AUX)
 with torch.no_grad():
  inp=train.get(train.order(1,rank)[:2]);pred=net(*inp)
  ctrl=torch.arange(42,device='cuda')%6;ctrl[6:]=(ctrl[6:]+1)%6
  delta=(net(*inp,controls=ctrl)[:,:6]-pred[:,:6]).abs().max()
  assert delta.item()==0,delta
  say('first action isolation',delta.item())
 best=-1;start=0;beststep=0
 if (C/'resume.json').exists():
  meta=json.load(open(C/'resume.json'));start=meta['step'];best=meta['best'];beststep=meta['beststep']
  state=load(T/TASK/f'{start%1000}-{rank}.pt');assert state['step']==start
  opt.opt.load_state_dict(state['opt'])
  for (flat,ps,m),p in zip(opt.shards,state['master']):
   m.data.copy_(p);dist.all_gather_into_tensor(flat,m.detach().bfloat16())
  del state;torch.cuda.empty_cache()
 (T/TASK).mkdir(exist_ok=True)
 limit=int(os.getenv('UMAXSTEPS','5000'))
 if AUX and not three:limit=json.load(open(S/'u'/'done.json'))['selected']
 say('start',start,'global batch',B*6,'limit',limit)
 if three and start==0:
  # Measure the unchanged 2D parent on the 3D validation inputs. It is not eligible for selection.
  with torch.random.fork_rng(devices=[rank]):
   metrics={k:evaluate(net,db,rank) for k,db in dev.items()}
   say('before 3D updates',TASK,round(minimum(metrics),5),status(metrics))
   if not rank:savejson(metrics,C/'val-0.json')
   if os.getenv('REAL_STAGE')=='1':
    # The zero-transfer trace is isolated from the optimizer, validation score, and seed.
    zero=evaluate(net,Bank('blind'),rank,C/'before-blind.npz')
    if not rank:savejson(zero,C/'before-blind.json')
  net.train()
 for step in range(start+1,limit+1):
  ts=time.monotonic();ix=train.order(step,rank);net.train()
  y=torch.tensor(train.y[ix],device='cuda',dtype=torch.long)
  w=torch.tensor(train.w[ix],device='cuda')
  out=net(*train.get(ix),states=AUX);sl=0.
  if AUX:
   out,h=out
   targets=torch.tensor(train.post[ix],device='cuda',dtype=torch.float32)
   weights=torch.tensor(train.sw[ix],device='cuda')
   sl=(F.binary_cross_entropy_with_logits(h,targets.clamp_min(0),reduction='none')*weights).sum()/B/.75
  loss=(F.cross_entropy(out.transpose(1,2),y,reduction='none')*w).sum()/B+.5*sl
  loss.backward()
  gn,_=opt.step(.82*min(1,step/75)*(.12+.88*.5*(1+math.cos(math.pi*step/5000))))
  assert torch.isfinite(gn)
  if step<=start+3 or step%10==0:
   dist.all_reduce(loss.detach());say(TASK,step,round(loss.item()/6,5),round(float(sl),5),round(gn.item(),3),round(time.monotonic()-ts,3),round(torch.cuda.max_memory_allocated()/1e9,2))
  if step%500:continue
  metrics={k:evaluate(net,db,rank) for k,db in dev.items()};score=minimum(metrics)
  say('val',TASK,step,round(score,5),status(metrics))
  if not rank:
   savejson(metrics,C/f'val-{step}.json')
   if score>best or (AUX and not three and step==limit):save(dict(step=step,model=net.state_dict()),C/'best.pt')
  if score>best or (AUX and not three and step==limit):best=score;beststep=step
  save(dict(step=step,opt=opt.opt.state_dict(),master=[v.detach().cpu()for v in opt.params]),T/TASK/f'{step%1000}-{rank}.pt')
  dist.barrier()
  if not rank:savejson(dict(step=step,best=best,beststep=beststep),C/'resume.json')
  if (not AUX or three) and score>=.95:break
 else:step=limit
 # Match both branches at the same selected validation step when the gate is unmet.
 if beststep!=step:net.load_state_dict(load(C/'best.pt')['model'])
 result={k:evaluate(net,Bank(k),rank,C/(k+'.npz')) for k in ['blind','test']}
 if not rank:
  savejson(dict(selected=beststep,updates=step,best=best,test=result),C/'done.json')
  say('finished',TASK,beststep,status(result))
 dist.barrier()
