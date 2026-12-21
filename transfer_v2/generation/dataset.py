"""Join the new episodes and untouched legacy replay data. Pixel hashes, no label-based anchor selection."""
import os,json,hashlib,sys,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
import points
from world import F,D,A,classes,rules,R
T,W,S,O,OT=map(lambda k:Path(os.environ[k]),('T','GWORK','S','OLD','OT'))
three=os.getenv('WORLD3D')=='1'
def lines(f):return map(json.loads,open(f))
def trajectory(r):
 if three:
  from stages3d import trajectory3d
  return trajectory3d(r)
 def ease(t):return t*t*(3-2*t)
 def pos(s,z,u):
  p,q=s[0],z[0];f=r['game']==F
  if f and s[4]:return [(106+104*(p%7))/836,(139+143*362/470)/640]
  v=ease(min(1,4*u)) if f and z[4] else ease(u)
  x=(p%7)*(1-v)+(q%7)*v
  y=(p//7)*(1-v)+(q//7)*v
  cy=329+56*y if f else 172+62*y
  if f and z[4]:cy=329+(263-120*ease(max(0,(u-.29)/.71))-329)*v
  return [(106+104*x)/836,(139+cy*362/470)/640]
 states=r['states']
 return [pos(states[0],states[0],0)]+[pos(s,z,k/4)for s,z in zip(states,states[1:])for k in range(1,5)]
def new_meta(r):
 d=T/'frames'/r['uid']
 assert (d/'ok').exists()
 xy=trajectory(r);assert len(xy)==17
 out=[]
 for i in range(2):
  h=hashlib.sha256((d/f'{i*8}.jpg').read_bytes()).hexdigest()
  out.append(dict(uid=r['uid']+'-b'+str(i),clip=r['uid'],block=i,image=h,game=r['game'],split=r['split'],actions=r['actions'][2*i:2*i+2],events=r['events'][2*i:2*i+2],rule=r['rule'],tiny=False,legacy=False,xy=xy[8*i:8*i+9]))
 return out
def write(rows,name):
 with open(W/(name+'.jsonl'),'w')as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def build():
 tags=['train','val','testA','testB','testC','keys']
 rows=[r for z in tags if (W/(z+'.jsonl')).exists() for r in lines(W/(z+'.jsonl'))]
 with ThreadPoolExecutor(16)as pool:blocks=[x for zz in pool.map(new_meta,rows)for x in zz]
 if not three:
  old=O/'generation'
  for f,a in [('manifest',rows),('blocks',blocks)]:
   for z in lines(old/(f+'.jsonl')):
    z['legacy']=True
    if z['split']=='val':z['split']='oldval'
    a.append(z)
 assert len({r['uid'] for r in rows})==len(rows) and len(blocks)==2*len(rows)
 assert all(r['clip']==rows[i//2]['uid'] and r['block']==i%2 for i,r in enumerate(blocks))
 assert all((r['game'],r['rule'])in rules for r in rows)
 parts=defaultdict(set);new=defaultdict(set);old=defaultdict(set)
 for b in blocks:
  sp=b['split'];p='train' if sp=='train' else 'val' if sp in ('val','oldval') else 'test'
  parts[p].add(b['image']);(old if b['legacy'] else new)[p].add(b['image'])
 stats={'clips':dict(Counter(x['split']for x in rows)),'blocks':dict(Counter(x['split']for x in blocks)),'old_train':len(old['train']),'new_train':len(new['train']),'overlaps':{a+'-'+b:len(parts[a]&parts[b])for a in parts for b in parts if a<b}}
 print(stats,flush=True)
 assert sum(stats['overlaps'].values())==0
 for i,r in enumerate(rows):
  if not r.get('legacy'):r['image']=blocks[2*i]['image']
 write(rows,'manifest');write(blocks,'blocks')
 (S/'data/combined.json').write_text(json.dumps(stats,indent=2))
 return rows,blocks
def anchors(blocks):
 needed={b['image']:b for b in blocks if not b.get('legacy') and b['split']=='train'}
 bank=points.templates()
 ans={}if three else json.load(open(O/'generation/anchors.json'))
 def get(r):
  im=cv2.imread(str(T/'frames'/r['clip']/f"{r['block']*8}.jpg"))[:,:,::-1]
  return points.locate(im,r['game'],bank).tolist()
 import time
 start=time.time()
 with ThreadPoolExecutor(12) as pool:
  for j,(h,pt) in enumerate(zip(needed,pool.map(get,needed.values()))):
   ans[h]=pt
   if j%5000==0:print('detected',j,len(needed),round(time.time()-start,1),flush=True)
 result={}
 for g in (D,F):
  for k in [0,1]:
   err=np.array([np.linalg.norm(np.array(ans[x['image']])-np.array(x['xy'][0])*320) for x in blocks if x['game']==g and x['block']==k and x['split']=='train' and not x.get('legacy')])
   result[g+str(k)]=dict(n=len(err),mean=float(err.mean()),incorrect=int((err>5).sum()),acc=float((err<=5).mean()))
 print('train anchor',result,flush=True)
 (S/'data/detector.json').write_text(json.dumps(result,indent=2))
 (W/'anchors.json').write_text(json.dumps(ans))
if __name__=='__main__':
 if 'anchors'in sys.argv:anchors(list(lines(W/'blocks.jsonl')))
 else:
  rows,blocks=build()
  if 'no-anchors' not in sys.argv:anchors(blocks)
