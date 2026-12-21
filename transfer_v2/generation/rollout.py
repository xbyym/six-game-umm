"""Four-action closed loop. Re-observe frame 8 only. Swap donors use the recipient's current RGB."""
from generative import *
from encode import getframe,holds,encode
from points import locate,templates
import torch.distributed as dist
import gc,subprocess
from videoio import put,sha,choose,folder
import baseline
from collections import defaultdict
@lru_cache(maxsize=1)
def noise_aliases():
 # Cross-renderer comparisons reuse the baseline's RNG key. The map is a function of current
 # first-frame JPEG bytes only. The actual VAE and feature keys still use target RGB.
 return json.loads((out/'noise-aliases.json').read_bytes())
def noise(r,j):
 image=r['image']
 if os.getenv('INVENTORY_PROBE')=='1':image='constant-jetty-1214'
 elif os.getenv('REAL_STAGE')=='1':image=noise_aliases()[image]
 seed=(image,r['actions'][:2*(j+1)],j)
 g=torch.Generator().manual_seed(int(hashlib.sha256(str(seed).encode()).hexdigest()[:12],16))
 return torch.randn((2,40,40,48),generator=g)*.1
def decode(vae,z):
 with torch.autocast('cuda',BF):
  y=vae.decode(z.permute(0,4,1,2,3).contiguous().bfloat16())
 assert y.shape[1:]==(3,9,640,640) and torch.isfinite(y).all()
 return ((y[:,:,1:].permute(0,2,3,4,1)+1)*127.5).round().clamp(0,255).byte().contiguous().cpu().numpy()
def first_frame(r):
 return getframe(dict(clip=r['uid'],block=0,legacy=r.get('legacy',False)),0)
def static_first(vae,raw,rs,pool):
 d=T/'gen/statics'
 def path(r):return d/(hashlib.sha256(r['image'].encode()).hexdigest()+'.bf16')
 paths=[path(r)for r in rs]
 if all(p.exists()for p in paths):
  x=np.stack(list(pool.map(lambda p:np.fromfile(p,dtype='int16').reshape(3,40,40,48),paths)))
  return torch.from_numpy(x).view(BF).cuda()
 st=holds(vae,torch.from_numpy(raw).cuda())
 d.mkdir(parents=True,exist_ok=True)
 for z,p in zip(st.contiguous().cpu().view(torch.int16).numpy(),paths):
  if not p.exists():
   temp=p.with_suffix('.'+str(os.getpid())+'.tmp');z.tofile(temp);temp.replace(p)
 return st
def code(model,pub,visible,mode,donors=None,verify=False):
 rgb=torch.from_numpy(visible).cuda()
 state=[] if AUX else None
 z,ans=features(model,prompt(pub),rgb,verify=verify,readout=state)
 z=z[kind];axis=3 if native else 2
 if event_only:assert mode=='base'
 receiver=[[classes[r['game']][i]for i in pair]for r,pair in zip(pub,ans.argmax(-1).tolist())]
 donor=None
 if mode in ('swape','swapv'):
  assert donors is not None and len(donors)==len(pub)
  alt=[dict(r,rule=t)for r,t in zip(pub,donors)]
  assert all(a['rule']!=b['rule'] for a,b in zip(pub,alt))
  # Keep the current receiver frame even if rollouts have already diverged at the block boundary.
  z2,ans2=features(model,prompt(alt),rgb);z2=z2[kind]
  donor=[[classes[r['game']][i]for i in pair]for r,pair in zip(pub,ans2.argmax(-1).tolist())]
  v,e=z.split([z.size(axis)-2,2],axis);vp,ep=z2.split([z2.size(axis)-2,2],axis)
  joined=torch.cat((v,ep)if mode=='swape'else (vp,e),axis)
  if verify:
   assert torch.equal(joined.narrow(axis,0,v.size(axis)),v if mode=='swape'else vp)
   assert torch.equal(joined.narrow(axis,v.size(axis),2),ep if mode=='swape'else e)
  z=joined
 else:
  original=z
  z=intervene(z,mode)
  if event_only:
   assert z.size(axis)==2
   if verify:assert torch.equal(z,original.narrow(axis,original.size(axis)-2,2))
 return (z,None),receiver,donor,state
@torch.no_grad()
def rollout_batch(net,vae,umm,detector,rs,first,pool,mode='base',donors=None,verify=False):
 assert first.shape==(len(rs),640,640,3)
 visible=first;out=[];events=[];states=[];tracks=[];digests=[];alt=[]
 for j in range(2):
  pub=[dict(game=r['game'],rule=r['rule'],actions=r['actions'][2*j:2*j+2])for r in rs]
  anchors=list(pool.map(lambda p:locate(p[0],p[1]['game'],detector),zip(visible,pub)))
  a,p=conditions(pub,anchors)
  static=static_first(vae,visible,rs,pool)if j==0 else holds(vae,torch.from_numpy(visible).cuda())
  n=torch.stack([noise(r,j)for r in rs]).cuda()
  if umm is None:
   assert which=='pure' and mode=='base'
   z=baseline.sample(net,(static,baseline.rules_for(pub).cuda(),a.cuda(),p.cuda()),n)
   ev=don=state=None
  else:
   memory,ev,don,state=code(umm,pub,visible,mode,donors,verify)
   z=sample(net,(static,a.cuda(),a.cuda(),p.cuda(),memory),n)
   del memory
  assert torch.isfinite(z).all()
  y=decode(vae,z)
  digests.append(list(pool.map(sha,visible)))
  out.append(y);events.append(ev);alt.append(don);states.append(state)
  tracks.append(torch.cat((p[:,0],p[:,1,1:]),1).numpy())
  visible=np.ascontiguousarray(y[:,-1])
 def combine(arr,i):return None if arr[0]is None else arr[0][i]+arr[1][i]
 return [(np.concatenate([u[i]for u in out]),dict(events=combine(events,i),state_readout=combine(states,i),donor=combine(alt,i),route=[u[i].tolist() for u in tracks],condition=[a[i]for a in digests]))for i in range(len(rs))]
def partners(rows):
 by=defaultdict(list);res={}
 for r in rows:
  if r.get('pair'):by[r['pair']].append(r)
 for a,b in by.values():
  assert a['actions']==b['actions'] and a['rule']!=b['rule'] and a['image']==b['image'] and a['game']==b['game']
  res[a['uid']]=b['rule'];res[b['uid']]=a['rule']
 return res
def clean_source(model):
 if which=='q27'and model is not None:model.geometry.cache_clear()
def tag_of(phase,step,mode):
 return f'{phase}-{step:06}'+(''if mode=='base'else '-'+mode)
def score(tag,rank):
 if rank:return
 f=open(root/(tag+'.log'),'w')
 proc=subprocess.Popen(['python3','-u','generation/measure.py',tag],stdout=f,stderr=subprocess.STDOUT)
 f.close();return proc
def done(tag):
 return (root/'metrics'/(tag+'.json')).exists() and (root/'records'/(tag+'.json')).exists()
@torch.no_grad()
def evaluate(net,step,rank,phases,modes=('base',),source=None,score_jobs=None,ceiling=False):
 if isinstance(phases,str):phases=[phases]
 rows=manifest()
 alias=[(phase,m,tag_of(phase,step,m))for phase in phases for m in modes]
 if not rank:todo=[(p,m,t)for p,m,t in alias if not done(t)]
 obj=[todo if not rank else None];dist.broadcast_object_list(obj,0);todo=obj[0]
 if not todo:return
 if net is not None:net.eval()
 gc.collect();torch.cuda.empty_cache()
 umm=None if ceiling else (restore_source() if source is None else source)
 detector=templates();vae=codec()
 order=None
 inventory=os.getenv('INVENTORY_PROBE')=='1'
 if (os.getenv('REAL_STAGE')=='1' or inventory)and not ceiling:
  from standard_eval import Uniform
  order=Uniform(which)
 if inventory and umm is not None:
  from controlled_eval import evaluate as evaluate_boards
  evaluate_boards(umm,rank)
  clean_source(umm)
  torch.cuda.empty_cache()
 bs=int(os.getenv('EVAL_BATCH','4' if which=='q27'else '8'))
 with ThreadPoolExecutor(5)as pool,ThreadPoolExecutor(3)as writer:
  for phase,mode,tag in todo:
   start=time.time();group=choose(rows,phase)
   assert group,(phase,len(group))
   mates=partners(group)if mode.startswith('swap')else {}
   d=folder()/tag;d.mkdir(parents=True,exist_ok=True)
   mine=[r for r in group[rank::6]if not (d/(r['uid']+'.zst')).exists()]
   if not rank:print(time.ctime(),'eval',tag,len(group),len(mine),'batch',bs,flush=True)
   pending=[];writing=[]
   for j in range(0,len(mine),bs):
    batch=mine[j:j+bs]
    if not pending:pending=[pool.submit(first_frame,r) for r in batch]
    first=np.stack([f.result()for f in pending]);pending=[pool.submit(first_frame,r) for r in mine[j+bs:j+2*bs]]
    inputs=[{k:r[k]for k in ('game','rule','actions','image')}for r in batch]
    if ceiling:
     static_first(vae,first,inputs,pool)
     gt=[]
     for k in [0,1]:
      def read9(r):
       b=dict(clip=r['uid'],legacy=r.get('legacy',False),block=k)
       return np.stack([getframe(b,h)for h in range(9)])
      x=torch.from_numpy(np.stack(list(pool.map(read9,batch)))).cuda()
      gt.append(decode(vae,encode(vae,x)))
     outputs=[(np.concatenate([a,b]),dict(condition=[sha(c),sha(a[-1])],events=None,route=None,donor=None,reference=True))for a,b,c in zip(*gt,first)]
    else:
     donors=[mates[r['uid']] for r in batch]if mates else None
     outputs=rollout_batch(net,vae,umm,detector,inputs,first,pool,mode,donors,j==0 and phase in ('check','fast','ablate'))
    for future in writing:future.result()
    writing=[]
    for (video,meta),r in zip(outputs,batch):
     writing.append(writer.submit(put,d/(r['uid']+'.zst'),video,dict(**meta,uid=r['uid'],mode=mode,step=step)))
    if not rank and j%(bs*10)==0:print('eval batch',tag,j,len(mine),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
   for future in writing:future.result()
   if order is not None:order.verify()
   dist.barrier()
   if not rank:
    assert {p.stem for p in d.glob('*.zst')}=={r['uid']for r in group}
    meta=dict(tag=tag,step=step,phase=phase,mode=mode,clips=len(group),seconds=time.time()-start,closed_loop=not ceiling,branch=TASK,source=which,native=native,reference=ceiling)
    if order is not None:meta.update(order.verify())
    savejson(meta,d/'complete.json')
    print(time.ctime(),'eval complete',meta,flush=True)
    if score_jobs is not None:score_jobs.append((tag,score(tag,rank)))
   dist.barrier()
 if order is not None:order.restore()
 del vae
 if (root.name in ('O1','F1','O3','F3','FS1','FS3') and 'testB'in phases and os.getenv('WORLD3D')!='1' and os.getenv('BOARD_AUDIT','1')=='1'):
  from controlled_eval import evaluate as board
  torch.cuda.empty_cache()
  board(umm,rank)
  from paired_features import audit as audit_conditions
  audit_conditions(umm,rank,rows)
  from reobserve import score as measure_gt
  measure_gt(umm,rank,rows)
  if AUX and 'keys' in phases:measure_gt(umm,rank,rows,keys=True)
 if source is None:clean_source(umm)
 del umm
 gc.collect();torch.cuda.empty_cache()
 dist.barrier()
def finish_scores(jobs):
 for tag,p in jobs:
  assert p.wait()==0 and done(tag),(tag,p.returncode)
