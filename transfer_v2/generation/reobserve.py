"""Separate diagnostic only. Feed the engine frame after action 2 to the frozen understanding model.
The resulting predictions never enter a video generator, its cache, or any checkpoint decision.
"""
from conditioning import TASK,AUX,S,which,prompt,restore_source,manifest,getframe,classes,savejson
from videoio import choose,sha
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import torch,os,time,json,numpy as np
import torch.distributed as dist
def opportunities(rows):
 grouped=defaultdict(list)
 for r in rows:
  if r['split']in ('testA','testB','testC'):grouped[r['pair']].append(r)
 assert len(grouped)==3000
 for a,b in grouped.values():
  assert a['actions']==b['actions']and a['image']==b['image']
  first=next(i for i,(x,y)in enumerate(zip(a['events'],b['events']))if set(x)!=set(y))
  if first>=2:
   assert not a['states'][2][-1] and not b['states'][2][-1]
   yield a;yield b
@torch.no_grad()
def score(model,rank,rows,*,keys=False):
 p=S/'report/reobserve'/(TASK+('-keys'if keys else '')+'.json')
 stat=[p.exists()if not rank else None]
 dist.broadcast_object_list(stat,0)
 if stat[0]:return
 rs=choose(rows,'keys')if keys else list(opportunities(rows))
 if keys:assert AUX and TASK in ('us','qs') and len(rs)==2000
 q=which=='q27'
 bs=int(os.getenv('EVAL_BATCH','8'if q else '12'))
 # Keep batch positions modulo world size; tail batches need not be equal.
 mine=rs[rank::6];out=[]
 def load(r):return getframe(dict(clip=r['uid'],block=1),0)
 tic=time.monotonic()
 with ThreadPoolExecutor(4)as pool:
  for k in range(0,len(mine),bs):
   batch=mine[k:k+bs]
   images=list(pool.map(load,batch))
   vis=torch.from_numpy(np.stack(images)).cuda()
   sel=prompt([dict(game=r['game'],rule=r['rule'],actions=r['actions'][2:])for r in batch])
   if q:
    y=model(vis,sel)
    if AUX:aux=model.state_logits
   else:
    _,a,b=sel.T
    ids=torch.stack([a,6+6*a+b],-1)
    ix=torch.arange(len(batch),device='cuda')[:,None]
    pred=model(vis,sel[:,0],states=AUX)
    if AUX:
     logits,states=pred;aux=states[ix,ids]
    else:logits=pred
    y=logits[ix,ids]
   assert y.isfinite().all()and y.shape[:2]==(len(batch),2)
   ev=y.argmax(-1).tolist()
   if AUX:
    assert aux.isfinite().all() and aux.shape==(len(batch),2,9)
    states=(aux>0).int().tolist()
   for i,(r,img)in enumerate(zip(batch,images)):
    out.append(dict(uid=r['uid'],pair=r['pair'],image8=sha(img),events=[classes[r['game']][j]for j in ev[i]],state=states[i] if AUX else None))
 results=[None]*6 if not rank else None
 dist.gather_object(out,results,dst=0)
 if not rank:
  values={r['uid']:r for part in results for r in part}
  assert len(values)==len(rs)
  if keys:
   p.parent.mkdir(exist_ok=True,parents=True)
   savejson(dict(task=TASK,eval_only=True,observed='engine frame 8',clips=len(rs),predictions=values),p)
   print('key control on engine frame 8',TASK,len(rs),'clips, elapsed',round(time.monotonic()-tic,2),flush=True)
  else:
   same=sum(values[a['uid']]['image8']==values[b['uid']]['image8']for a,b in zip(rs[::2],rs[1::2]))
   p.parent.mkdir(exist_ok=True,parents=True)
   savejson(dict(task=TASK,eval_only=True,observed='engine frame 8',pairs=len(rs)//2,identical=same,predictions=values),p)
   print('independent engine frame 8 diagnostic',TASK,len(rs)//2,'pairs, identical',same,'elapsed',round(time.monotonic()-tic,2),flush=True)
 dist.barrier()
if __name__=='__main__':
 from fit import initialize,rank
 initialize()
 model=restore_source()
 score(model,rank,manifest())
 if AUX:score(model,rank,manifest(),keys=True)
 dist.destroy_process_group()
