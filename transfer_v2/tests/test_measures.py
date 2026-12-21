from measure import *
from videoio import put,sha
import tempfile
def truth(r):return np.stack([rgb(directory(r)/f'{k}.jpg')for k in range(1,17)])
with tempfile.TemporaryDirectory(dir=T)as name:
 d=Path(name);rows=load_manifest()
 group=choose(rows,'testC')if os.getenv('RELIGHT_STAGE')=='1'else choose(rows,'check')
 check=pairs0(group)
 if os.getenv('RELIGHT_STAGE')=='1':check=sum([[p for p in check if p[0]['game']==g][:4]for g in [F,D]],[])
 assert len(check)==8
 for a,b in check:
  if not (C/(a['uid']+'~'+b['uid']+'.npz')).exists():make_pair((a,b))
  images={};records=[]
  for r in [a,b]:
   y=truth(r);u=r['uid']
   put(d/(u+'.zst'),y,dict(condition=[sha(rgb(directory(r)/'0.jpg')),sha(y[7])],events=r['events'],route=None,donor=None,uid=u))
   im,rec=clip(r,d)
   assert all(p['ok']and p['strict']for p in rec['probes'])
   images[u]=im;records.append(rec)
  t=compare(a,b,*records,images)
  assert t is not None and t['strong']and t['under']and not t['flipped']
  x,y=a['uid'],b['uid'];images[x],images[y]=images[y],images[x]
  rev=compare(a,b,*records,images)
  assert rev['flipped']and not rev['strong']
  images[x]=images[y]
  hold=compare(a,b,*records,images)
  assert not hold['strong'] and not hold['flipped']
 print('GT/flip/duplicate calibration passed',len(check))
 records=[]
 for r in choose(rows,'keys')[:18]:
  if not (C/(r['uid']+'.npz')).exists():
   from dataset import trajectory
   make((r,np.array(trajectory(r))*320,[]))
  y=truth(r);u=r['uid']
  put(d/(u+'.zst'),y,dict(condition=[sha(rgb(directory(r)/'0.jpg')),sha(y[7])],events=r['events'],route=None,donor=None,uid=u))
  im,rec=clip(r,d);records.append(rec)
  assert all(p.get('ownership')is not False and p['ok']for p in rec['probes'])
 state=key_scores(records)
 print('GT pickup',state['pickup'])
 assert state['pickup']['both']['accuracy']==1
 print('PASS')
