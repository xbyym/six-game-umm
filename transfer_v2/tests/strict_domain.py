"""Independent input and output checks for all four-action games.
A failed assertion blocks adoption of the data. Does not load a model or a prediction.
Recheck decoded RGB of every frame, game and action invariants, held-out geometry, cue support.
"""
import os,sys,hashlib,itertools,json,cv2,time,csv,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import numpy as np
from world import R,D,F,A,seq,on,EVENTS,around,allowed,flags,digest,NEIGH
from sample import accept,statekey
S=Path(os.environ['S']);T=Path(os.environ['T']);W=Path(os.environ['GWORK'])
assert os.environ['WORLD3D']=='1'
cv2.setNumThreads(1)
parts=('testC','keys')if os.getenv('RELIGHT_STAGE')=='1'else ('train','val','testA','testB','testC','keys')
def js(p):return json.loads(p.read_bytes())
def write(p,r):
 t=p.with_suffix('.new')
 t.write_text(json.dumps(r,indent=1,ensure_ascii=False));t.replace(p)
def checksum(x):return hashlib.sha256(x).hexdigest()
def subset(r):
 k=r.get('split','')
 return 'train'if k in ('train','new')else 'val'if k in ('val','dev')else 'held_out'
def validate_stage(r):
 g=r['game'];l=r['l'];rule=R[r['code']]
 assert g in (F,D) and r['rule']==rule['rule'] and r['ri']==rule['ri']and r['group']==rule['group']
 assert r['image']==statekey(l,rule,r['s'])and r['layout']==digest([g,l])
 assert accept(rule,r['s'])
 split=r.get('split')
 if split in ('train','testA','testB','testC'):assert r['group']==('A'if split=='train'else split[-1])
 if split in ('new','dev'):assert r['group']in ('A','B')
 if g==F:
  assert l['d']in (-1,1) and l['x']in range(1,6)
  loc=[l[k]for k in ('x','npc','parcel','ticket','fuel')if l[k]>=0]
  assert len(loc)==len(set(loc))and max(loc)<21
  key=(g,l['x'],l['npc'])
 else:
  assert l['gate']in range(7)
  active=[k for k in [l['gate'],l['pad'],l['padB'],l['lever'],l['leverB'],*l['walls']]if k>=0]
  assert len(active)==len(set(active))and max(active)<35
  if l['leverB']>=0:assert around(l['lever'],l['leverB'])>=3
  key=(g,max(l['walls']))
 states=r.get('states',[r['s']])
 for st in states:
  p,m,c,d,w=st
  assert m in range(16)and w in (0,1)and accept(rule,st)
  if g==F:
   assert (p==l['x']-7)if w else (p in range(21)and p!=l['npc'])
   assert c==d==-1
   for b,k in [(2,'ticket'),(3,'fuel')]:
    if l[k]<0:assert not (m&(1<<b))
  else:
   positions=[p,c]+([d]if d>=0 else [])
   assert len(set(positions))==len(positions)
   assert all(v in range(35)and v not in [l['lever'],l['leverB'],*l['walls']] for v in positions)
   assert l['gate'] not in (c,d)
   assert m==flags(l,c,d,m)
   assert w==int(p==l['gate']and on(rule,m))
 if 'actions'not in r:return key
 assert len(r['actions'])==len(r['events'])==4 and len(states)==5 and r['s']==states[0]
 z,events=seq(l,rule,r['s'],[A.index(v)for v in r['actions']])
 assert list(map(list,z))==states and r['events']==events
 for a,b,k,event in zip(states,states[1:],r['actions'],r['events']):
  if a[-1]:
   assert a==b and not event
   continue
  if g==F:
   picked=[k=='interact' and l[obj]>=0 and around(a[0],l[obj])<=1 and not a[1]>>i&1 and allowed(rule,a[1],i)for i,obj in enumerate(['npc','parcel','ticket','fuel'])]
   assert a[1]&b[1]==a[1]
   assert set(event)-{'depart'}=={name for name,yes in zip(EVENTS,picked)if yes}
   assert sum(1<<i for i,x in enumerate(picked)if x)==(a[1]^b[1])
   assert ('depart'in event)==bool(b[4])==(k=='up'and a[0]==l['x']and bool(on(rule,a[1])))
  else:
   for i in [2,3]:
    if a[i]!=b[i]:
     assert b[0]==a[i]and around(a[i],b[i])==1 and b[i]-a[i]==b[0]-a[0]
   for i,obj in [(1,'lever'),(3,'leverB')]:
    if (a[1]^b[1])>>i&1:
     assert (k=='interact' and a[0]in NEIGH[l[obj]])or (rule['guard'] and rule['guard'][2]and rule['guard'][0]==i and not allowed(rule,b[1],i))
   assert ('gate_open'in event)==bool(on(rule,b[1])and not on(rule,a[1]))
   assert ('gate_closed'in event)==bool(on(rule,a[1])and not on(rule,b[1]))
 return key
def logic():
 partitions=defaultdict(set);layout=defaultdict(set);summary={}
 for k in ['new','dev','blind',*parts]:
  source=W/(k+'.jsonl');counts=Counter();seen=set();errs=Counter();num=0
  for r in map(json.loads,open(source)):
   r['split']=k;num+=1
   try:key=validate_stage(r)
   except Exception:
    print('Inconsistent label',k,num,str(r)[:690],flush=True);raise
   counts[r['game']]+=1
   t=subset(r);partitions[t].add(key);layout[t].add(r['layout']);seen.add(r['code'])
   if 'actions'in r:
    for st,ev,act in zip(r['states'],r['events'],r['actions']):
     if not st[-1]and act=='interact':errs[r['game']+('/effect'if ev else'/no_effect')]+=1
  summary[k]=dict(rows=num,scenes=counts,rules=len(seen),interactions=errs,manifest_sha256=checksum(source.read_bytes()))
  print(k,summary[k]['rows'],len(seen),'valid',flush=True)
 for k,h in itertools.combinations(partitions,2):
  assert not (partitions[k]&partitions[h]),(k,h,partitions[k]&partitions[h])
  assert not (layout[k]&layout[h])
 result=dict(groups=summary,partitions={k:sorted(v)for k,v in partitions.items()},layouts={k:len(v)for k,v in layout.items()},geometry_overlap=0,layout_overlap=0)
 write(S/'data/strict-geometry.json',result)
def framecheck(r):
 uid=r['uid'];path=T/'frames'/uid
 assert (path/'ok').exists()
 pix=[]
 for j in range(17):
  p=path/f'{j}.jpg'
  buf=p.read_bytes()
  assert buf[:2]==b'\xff\xd8'and buf[-2:]==b'\xff\xd9',p
  ck=checksum(buf)
  if len(pix)and ck==last:
   pix.append(pix[-1]);continue
  im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
  assert im.shape==(640,640,3)and im.dtype==np.uint8 and int(im.max())-int(im.min())>30,p
  pix.append(checksum(im));last=ck
 holds=0;transitions=0;stills=0
 for j,(a,b) in enumerate(zip(r['states'],r['states'][1:])):
  if a==b:
   assert len(set(pix[4*j:4*j+5]))==1,(uid,j,'hold')
   holds+=1
  else:
   transitions+=1
   if pix[4*j]==pix[4*j+4]:stills+=1
 return uid,pix,holds,transitions,stills
def pixel_test():
 now=time.monotonic()
 archives=defaultdict(set);summary={}
 manifest=(S/'data/strict-frame-hashes.jsonl');dest=manifest.with_suffix('.new')
 with ThreadPoolExecutor(int(os.getenv('TEST_THREADS','22')))as pool,dest.open('w')as out:
  for k in parts:
   rows=list(map(json.loads,open(W/(k+'.jsonl'))))
   bucket=subset(rows[0]);clips={};pairs=defaultdict(list);tot=Counter()
   for row,(uid,pix,h,m,st) in zip(rows,pool.map(framecheck,rows),strict=True):
    assert row['uid']==uid and len(pix)==17 and uid not in clips
    archives[bucket].update(pix)
    out.write(json.dumps([uid,pix],separators=(',',':'))+'\n')
    clips[uid]=pix;tot.update(clips=1,frames=len(pix),holds=h,transitions=m,fixed_endpoints=st)
    if row.get('pair'):pairs[row['pair']].append(row)
    if len(clips)%2500==0:print(k,len(clips),round(time.monotonic()-now,2),flush=True)
   for key,items in pairs.items():
    a,b=items
    assert a['code']!=b['code'] and a['rule']!=b['rule']
    for label in ('l','s','image','game','actions','group'):assert a[label]==b[label]
    i=next(j for j,(x,y)in enumerate(zip(a['events'],b['events']))if set(x)!=set(y))
    l,r=clips[a['uid']],clips[b['uid']]
    assert l[:4*i+1]==r[:4*i+1],(key,i,'leak')
    tot['matched_prefix_frames']+=4*i+1;tot['pairs']+=1
    assert l[4*i+4]!=r[4*i+4],(key,i,'invisible')
    tot['different_at_event']+=1
   summary[k]=dict(tot)
   print(k,dict(tot),round(time.monotonic()-now,1),flush=True)
 counts={'/'.join([a,b]):len(archives[a]&archives[b])for a,b in itertools.combinations(archives,2)}
 print('Exact frame matches',counts,flush=True)
 # Report production defects before throwing. Never filter a failed case after scoring.
 result=dict(checked=summary,unique={k:len(v)for k,v in archives.items()},matches=counts,sha256=checksum(dest.read_bytes()),mode='BGR8 at all 17 instants; duplicate compressed bytes imply identical samples')
 out_path=S/'data/strict-frames.json'
 dest.replace(manifest);write(out_path,result)
 assert not any(counts.values()),counts
 assert not any(x.get('fixed_endpoints',0)for x in summary.values())
if __name__=='__main__':
 if '--frames'not in sys.argv:logic()
 if '--logic'not in sys.argv:pixel_test()
