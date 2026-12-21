"""Quantify which frozen condition slots change under a rule switch on held-out A/B pairs.
This is a descriptive representation audit, independent of the causal generator interventions.
"""
import os,torch,time,numpy as np,json
import torch.distributed as dist
from conditioning import S,T,TASK,which,prompt,features,getframe,savejson
from world import INDEX
from references import pairs0
from pathlib import Path
def difference(x):
 # Flatten token, head and channel axes separately within each of 36 depth slots.
 a=x[::2].reshape(len(x)//2,36,-1).float()
 b=x[1::2].reshape(len(a),36,-1).float()
 m=(a*a).sum(-1)
 n=(b*b).sum(-1)
 cos=(a*b).sum(-1)/(m*n).clamp_min(1e-20).sqrt()
 dist2=((a-b)**2).sum(-1)
 rel=(2*dist2/(m+n).clamp_min(1e-20)).sqrt()
 return torch.stack((cos,rel),dim=-1)
@torch.no_grad()
def audit(model,rank,rows):
 d=S/'report'/'representations';f=d/f'{TASK}.json'
 sentinel=[f.exists()if not rank else None];dist.broadcast_object_list(sentinel,0)
 if sentinel[0]:return
 pool=pairs0([r for r in rows if r['split']=='val'])
 assert len(pool)==144
 q=which=='q27';kinds=['q27'] if q else ['native','projected']
 local=pool[rank::6];data=[]
 start=time.monotonic()
 dims=model.loc.detach().tolist() if q else model.layout[1].tolist()
 for k in range(0,len(local),4):
  items=local[k:k+4];rgb=[];text=[];meta=[]
  for a,b in items:
   assert a['pair']==b['pair']and a['image']==b['image']and a['actions']==b['actions']
   img=getframe(dict(clip=a['uid'],block=0),0)
   rgb.extend([img,img])
   n=[]
   for r in [a,b]:
    text.append(dict(game=r['game'],rule=r['rule'],actions=r['actions'][:2]))
    n.append(dims[INDEX[r['game'],r['rule']]])
   meta.append(dict(uid=a['pair'],scene=a['game'],group=a['group'],lengths=n,same_length=n[0]==n[1],event_diff=[set(a['events'][i])!=set(b['events'][i])for i in (0,1)]))
  z,y=features(model,prompt(text),torch.from_numpy(np.stack(rgb)).cuda(),collect=kinds)
  hidden={}
  for key in kinds:
   pairs=[('rotated_key',z[key][:,:,0]),('value',z[key][:,:,1])] if key=='native'else [(key,z[key])]
   for kind,h in pairs:
    for name,slot in [('visual',h[:,:,:-2]),('event1',h[:,:,-2]),('event2',h[:,:,-1])]:
     hidden[kind+'_'+name]=difference(slot)
  actual=y.argmax(-1);actual=actual[::2]!=actual[1::2]
  stats=torch.stack(list(hidden.values()),dim=1)
  assert stats.isfinite().all()
  values=stats.cpu().numpy()
  for j,m in enumerate(meta):
   data.append(dict(**m,predicted_diff=actual[j].tolist(),**{k:v.tolist()for k,v in zip(hidden.keys(),values[j])}))
  del z,hidden,h,pairs,stats
 parts=[None]*6 if not rank else None
 dist.gather_object(data,parts,dst=0)
 if not rank:
  allpairs=sum(parts,[])
  assert len({r['uid']for r in allpairs})==144
  d.mkdir(exist_ok=True,parents=True)
  savejson(dict(understanding=TASK,definition='Each row is [cosine, RMS(a-b)/sqrt((mean(a^2)+mean(b^2))/2)], one row per depth',pairs=allpairs),f)
  print('counterfactual representation data',TASK,len(allpairs),'equal-length pairs',sum(t['same_length']for t in allpairs),'seconds',round(time.monotonic()-start,2),flush=True)
 dist.barrier()
