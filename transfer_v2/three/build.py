"""Prepare 3D versions of the same rules on exactly the same held-out layouts."""
from stage import Scene
from world import *
import multiprocessing as mp,cv2,sys,time,shutil,atexit
from collections import Counter
T=Path(os.environ['T']);S=Path(os.environ['S']);T2=Path(os.environ['TMP2']);S2=Path(os.environ['SAVE2']);W=T/'work'
assert T==T2/'three'
def complete_inputs(subset,rows,g):
 # Cover every feasible (rule, mask) without altering pairs, held out layouts,
 # rule frequencies, sampling scale or the first 50 examples in either scene.
 from sample import accept
 counts=Counter((a['code'],a['s'][1])for a in subset)
 available=[a for a in rows if a['game']==g and not a['pair']]
 audit=[]
 for r in CAT[g]:
  if r['group']!='A':continue
  k=r['code']
  for m in range(16):
   if not accept(r,(0,m))or counts[k,m]:continue
   new=next(a for a in available if a['code']==k and a['s'][1]==m)
   j=max((i for i,a in enumerate(subset)if i>=50 and not a['pair']and a['code']==k),key=lambda i:(counts[k,subset[i]['s'][1]],i))
   old=subset[j];y=old['s'][1];assert counts[k,y]>1
   audit.append(dict(game=g,rule=k,slot=j,before=old['uid'],after=new['uid'],old_mask=y,new_mask=m))
   counts[k,y]-=1;counts[k,m]+=1;subset[j]=new
 assert len(set(a['uid']for a in subset))==len(subset)
 return audit
def prepare():
 for k in ('lance.safetensors','gen/Wan2.2_VAE.pth'):
  if not (T/k).exists():(T/k).symlink_to(T2/k)
 for tag in ['val','testA','testB','testC','keys','train','new','dev','blind']:
  source=T2/'work'/(tag+'.jsonl')
  if tag=='train':
   rows=list(map(json.loads,open(source)));picked=[];changes=[]
   for g in [F,D]:
    paired=[r for r in rows if r['game']==g and r['pair']][:3600]
    solo=[r for r in rows if r['game']==g and not r['pair']][:6400]
    subset=paired[:20]+solo[:30]+paired[20:]+solo[30:]
    assert len(subset)==10000 and len(set(x['code']for x in subset))==56
    changes+=complete_inputs(subset,rows,g)
    picked+=subset
   (S/'data/mask-coverage.json').write_text(json.dumps(changes,indent=1))
   (W/source.name).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n'for r in picked))
  else:shutil.copy2(source,W/source.name)
  shutil.copy2(W/source.name,S/'data')
 for k in ['rules.json','new.npz','dev.npz','blind.npz']:shutil.copy2(S2/'data'/k,S/'data')
def init():
 global sc
 sc=Scene();atexit.register(sc.close)
def jpeg(x):
 ok,v=cv2.imencode('.jpg',cv2.cvtColor(x,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,97]);assert ok
 return v.tobytes()
from alternatives import alternatives
def produce(entry):
 purpose,row=entry
 l=row['l'];r=R[row['code']]
 sc.gate_override=None
 if purpose=='still':
  path=T/'images'/(row['image']+'.jpg')
  if not path.exists():
   a=sc.draw(l,r,row['s'],row['s'],1.)
   p=path.with_suffix('.tmp');p.write_bytes(jpeg(a));p.replace(path)
  return 1
 d=T/'frames'/row['uid'];d.mkdir(exist_ok=True)
 train=row['split']=='train'
 if (d/'ok').exists():return 0
 states=row['states'];s=states[0]
 last=jpeg(sc.draw(l,r,s,s,1.));(d/'0.jpg').write_bytes(last)
 n=1
 # Materialize exactly four frames per one-second action. Holds keep the same rendered RGB.
 for j,(s,z)in enumerate(zip(states,states[1:])):
  sc.gate_override=None
  for k in range(1,5):
   if s!=z:
    last=jpeg(sc.draw(l,r,s,z,k/4));n+=1
   (d/f'{j*4+k}.jpg').write_bytes(last)
  if s[4]:continue
  for name,y,override in alternatives(l,r,s,z,row['actions'][j],train):
   sc.gate_override=override
   (d/(str(j)+name+'.jpg')).write_bytes(jpeg(sc.draw(l,r,y,y,1.)))
   n+=1
 (d/'ok').write_text(str(n))
 return n
def run(tags):
 ts=time.time();p=int(os.getenv('WORKERS','24'));seen=set()
 with mp.get_context('fork').Pool(p,initializer=init)as pool:
  for tag in tags:
   rows=list(map(json.loads,open(W/(tag+'.jsonl'))))
   if tag in ('dev','blind','new'):
    ex=[]
    for r in rows:
     if r['image'] not in seen and not (T/'images'/(r['image']+'.jpg')).exists():ex.append(('still',r))
     seen.add(r['image'])
   else:ex=[('video',r)for r in rows if not (T/'frames'/r['uid']/'ok').exists()]
   print(time.ctime(),tag,'todo',len(ex),'workers',p,flush=True)
   pix=0
   for i,n in enumerate(pool.imap_unordered(produce,ex,chunksize=5 if tag not in ('new','dev','blind')else 32)):
    pix+=n
    if i%500==0:print(tag,i,len(ex),'rendered frames',pix,'seconds',round(time.time()-ts,1),flush=True)
   (T/'frames'/(tag+'.ready')).touch();print(time.ctime(),'finished',tag,pix,round(time.time()-ts,1),flush=True)
if __name__=='__main__':
 if 'prepare' in sys.argv:prepare()
 tasks=[t for t in sys.argv[1:]if t!='prepare']
 if tasks:run(tasks)
