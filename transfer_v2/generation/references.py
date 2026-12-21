"""Generate sparse visibility tests from paired engine renders. These files are only read by the scorer."""
import json,os,time,sys
from pathlib import Path
import numpy as np
import cv2
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from world import F,D,R,on
from videoio import sha,choose
T,OT,S,W=map(lambda s:Path(os.environ[s]),('T','OT','S','GWORK'))
three=os.environ.get('WORLD3D')=='1'
C=T/'references';C.mkdir(exist_ok=True)
cv2.setNumThreads(1)
def small(im):return cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA)
def rgb(p):
 im=cv2.imread(str(p));assert im is not None and im.shape==(640,640,3),str(p)
 return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
def directory(r):return (OT if r.get('legacy')else T)/'frames'/r['uid']
def owner_coords(r,z):
 if three:
  from stages3d import key_coords
  return key_coords(r,z)
 l=r['l'];p=z[0];a=l['npc'];d=l['d']
 conv=lambda x,y:[x*640/836,139+y*362/470]
 nx=106+104*(a%7)+35*d;ny=329+56*(a//7)-40
 px=106+104*(p%7)-d*(34+9*z[4]);py=(143 if z[4] else 329+56*(p//7))-39+23*z[4]
 return conv(px,py),conv(nx,ny)
def new_probes(r):
 d=(T/'tiny_probes'/r['uid']) if three and r['split']=='train' else directory(r)
 rule=R[r['code']]
 for j,(s,z)in enumerate(zip(r['states'],r['states'][1:])):
  if s[-1]:break
  vals=[]
  if r['game']==F:
   for i,k in enumerate(['key','cargo','ticket','fuel']):
    if r['simple']and i>=2:continue
    vals.append((k,bool((s[1]^z[1])>>i&1),bool(z[1]>>i&1)))
   if s[0]==r['l']['x'] and r['actions'][j]=='up':vals.append(('depart',bool(z[4]),bool(z[4])))
  else:
   for k,i in [('on',1),('onB',3)]:
    if k=='onB'and r['simple']:continue
    vals.append((k,bool((s[1]^z[1])>>i&1),bool(z[1]>>i&1)))
   vals.append(('open',on(rule,s[1])!=on(rule,z[1]),bool(on(rule,z[1]))))
  for name,changed,state in vals:
   alias={'open':'gate','on':'lever','onB':'leverB','cargo':'parcel'}.get(name,name)
   natural=name not in ('open','depart')
   yield dict(j=j,name=alias,changed=changed,state=state,natural=natural,interact=r['actions'][j]=='interact',file=str(d/f'{j}{name}.jpg'))
def make(row):
 r,coords,old_probes=row;f=C/(r['uid']+'.npz')
 if f.exists():return
 d=directory(r);first=sha(rgb(d/'0.jpg'))
 gt=[rgb(d/f'{k}.jpg')for k in range(1,17)]
 probes=old_probes if r.get('legacy')else new_probes(r)
 cases=[];pix=[];ref=[];alt=[];side=[];off=0
 for test in probes:
  j=test['j'];k=test['name']
  target=gt[4*j+3];counter=rgb(OT/'probes'/test['file'] if r.get('legacy')else test['file'])
  delta=cv2.absdiff(target,counter)
  zz=np.flatnonzero((delta.astype(np.uint16).sum(-1)>60).ravel()).astype(np.int32)
  mask=np.zeros(len(zz),'uint8')
  if not r.get('legacy')and k=='key':
   p,q=owner_coords(r,r['states'][j+1])
   xy=np.stack((zz%640,zz//640),1)
   dist=((xy[:,None,:]-np.array([p,q])[None])**2).sum(-1)
   mask=(dist.argmin(-1)+1).astype(np.uint8)
   mask[dist.min(-1)>36**2]=0
  item={key:v for key,v in test.items()if key in ('name','j','natural','changed','interact','state','layout')}
  cases.append(dict(**item,a=off,b=off+len(zz)))
  off+=len(zz)
  pix.append(zz);ref.append(target.reshape(-1,3)[zz]);alt.append(counter.reshape(-1,3)[zz]);side.append(mask)
 v=dict(coords=coords,gt=np.stack([small(x)for x in gt]),cases=json.dumps(cases),first=first)
 if cases:v.update(pix=np.concatenate(pix),ref=np.concatenate(ref),alt=np.concatenate(alt),side=np.concatenate(side))
 tmp=f.with_suffix('.partial')
 with open(tmp,'wb')as out:np.savez(out,**v)
 tmp.replace(f)
def pairs0(rows):
 new=defaultdict(list);legacy=defaultdict(list)
 for r in rows:
  if r.get('legacy'):legacy[(r['image'],*r['actions'])].append(r)
  elif r.get('pair'):new[r['pair']].append(r)
 out=[]
 for group in (new,legacy):
  for members in group.values():
   for a,b in combinations(sorted(members,key=lambda r:r['uid']),2):
    if a['events']!=b['events']:out.append((a,b))
 return out
def make_pair(ab):
 a,b=ab;u=a['uid'];v=b['uid'];p=C/(u+'~'+v+'.npz')
 if p.exists():
  with np.load(p)as z:return z['idx'].size
 with np.load(C/(u+'.npz'))as za,np.load(C/(v+'.npz'))as zb:
  assert za['first'].item()==zb['first'].item()
  ga=za['gt'].reshape(-1,3);gb=zb['gt'].reshape(-1,3)
 idx=np.flatnonzero((cv2.absdiff(ga,gb).sum(1)>60)).astype(np.int32)
 tmp=p.with_suffix('.partial')
 with open(tmp,'wb')as out:np.savez(out,idx=idx,ga=ga[idx],gb=gb[idx])
 tmp.replace(p)
 return idx.size
def load_manifest():return list(map(json.loads,open(W/'manifest.jsonl')))
def build():
 rows=load_manifest()
 selected=[r for r in rows if r['split'] not in ('train','oldval')]
 if three:selected+=choose(rows,'tiny')
 ids={r['uid']for r in selected};xy=defaultdict(list);probes=defaultdict(list)
 for b in map(json.loads,open(W/'blocks.jsonl')):
  if b['clip']in ids:xy[b['clip']].extend(b['xy'][b['block']:])
 if not three:
  for path in (OT/'probes').glob('targets-*.json'):
   for z in json.load(open(path)):
    if z['uid']in ids:probes[z['uid']].append(z)
 sub=[(r,np.array(xy[r['uid']],'f')*320,probes[r['uid']]) for r in selected]
 assert all(xy.shape==(17,2) for _,xy,_ in sub)
 ts=time.time();stats={}
 with ThreadPoolExecutor(int(os.getenv('REF_THREADS','18')))as pool:
  for k,_ in enumerate(pool.map(make,sub)):
   if k%250==0:print('render audit',k,len(sub),round(time.time()-ts,1),flush=True)
  for sp in ('val','testA','testB','testC','test','special','tiny'):
   batch=choose(selected,sp)
   if not batch:continue
   pairs=pairs0(batch)
   sizes=np.array(list(pool.map(make_pair,pairs)))
   stats[sp]=dict(clips=len(batch),pairs=len(pairs),visible=int((sizes>=64).sum()),min_size=int(sizes.min())if len(sizes)else 0)
   print(sp,stats[sp],flush=True)
 (S/'data/visibility.json').write_text(json.dumps(stats,indent=1))
 print('references ready',len(ids),round(time.time()-ts,1),flush=True)
if __name__=='__main__':build()
