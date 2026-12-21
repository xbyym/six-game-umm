"""Pair a new renderer with the ordinary 3D baseline at the level of public inputs.
All sampling keys are resolved by the JPEG digest of frame 0. No state, action outcome, or rule
is part of the alias. The same noise seed is used on ordinary, calibrated and alternate-light data.
"""
import os,itertools,sys,json,hashlib,time,cv2
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from videoio import choose
S,T,W,ROOT=map(lambda k:Path(os.environ[k]),['S','T','GWORK','SAVE2'])
assert os.getenv('REAL_STAGE')=='1'
SHIFT=os.getenv('RELIGHT_STAGE')=='1'
def load(f):return json.loads(f.read_bytes())
def write(p,d):
 s=p.with_suffix('.partial');s.write_text(json.dumps(d,indent=1,ensure_ascii=False));s.replace(p)
def read(f):return [json.loads(x)for x in f.open()]
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def align():
 src=ROOT/'three/data';ref={r['uid']:r for r in read(src/'manifest.jsonl')}
 img={};changed=Counter()
 rows=read(W/'manifest.jsonl')
 for r in rows:
  uid=r['uid'];v=ref[uid];a=r['image'];b=v['image']
  assert v==dict(r,image=b) and a!=b
  assert img.setdefault(a,b)==b,(uid,a,b)
  changed[r['split']]+=1
  assert digest(T/'frames'/uid/'0.jpg')==a
 assert len(rows)==(4000 if SHIFT else 28288)
 for f in [W,S/'data']:write(f/'noise-aliases.json',img)
 signature=dict(target=digest(W/'manifest.jsonl'),reference=digest(src/'manifest.jsonl'),aliases=digest(W/'noise-aliases.json'),unique=len(img),matched=changed)
 write(S/'data/paired-domain.json',signature)
 print('Matching public inputs and noise keys',signature,flush=True)
def all_frames():
 # Include ALL 17 instants when checking target understanding prompts for RGB collisions.
 sha_set=defaultdict(set)
 p=S/'data/strict-frame-hashes.jsonl'
 for uid,h in read(p):
  assert len(h)==17
  split='train'if uid.startswith('train-') else 'valid'if uid.startswith('val-') else 'test'
  sha_set['video',split].update(h)
 for k,fold in [('new','train'),('dev','valid'),('blind','test')]:
  sha_set['image',fold].update((S/'data'/(k+'.sha256')).read_text().splitlines())
 for k in ['train','val','test']:
  g='valid'if k=='val'else k
  sha_set['replay',g].update((Path(os.environ['TMP2'])/'decoded'/('old-'+k+'.txt')).read_text().splitlines())
 coll={'|'.join([*a,*b]):len(sha_set[a]&sha_set[b])for a,b in itertools.combinations(sorted(sha_set),2)if a[-1]!=b[-1]}
 summary={'unique':{'/'.join(k):len(v)for k,v in sha_set.items()},'cross_partition':coll,'method':'Decoded BGR, SHA256. All instants, all understanding data and 2D replay.'}
 write(S/'data/extended-domain-checks.json',summary)
 assert not any(coll.values()),coll
 print('All cross-split counts zero',summary['unique'])
def recalibrate():
 # Verify true/false contrast visibility and the positive and negative controls on every paired trajectory.
 C=T/'references'
 rows=read(W/'manifest.jsonl')
 def probe(r):
  with np.load(C/(r['uid']+'.npz'))as a:
   cases=json.loads(a['cases'].item());n=Counter()
   if not cases:return n
   side=a['side'];ref=a['ref'].astype('i2');alt=a['alt'].astype('i2')
   d=np.abs(ref-alt).sum(1);assert d.min()>60
   for c in cases:
    i,j=c['a'],c['b'];name=c['name']
    n['probes']+=1
    if j-i<48:n[name+'.excluded']+=1
    if name=='key':
     n['keys']+=1
     if min((side[i:j]==u).sum()for u in [1,2])<12:n['hands_unscorable']+=1
  return n
 def pair(ab):
  a,b=ab
  assert a['actions']==b['actions']and a['image']==b['image']
  p=C/(a['uid']+'~'+b['uid']+'.npz')
  with np.load(p)as z:
   gt=z['ga'].astype('i2');other=z['gb'].astype('i2');ix=z['idx']
   assert gt.shape==other.shape==(len(ix),3) and len(ix)>=64
   sep=np.abs(gt-other);assert np.min(sep.sum(1))>60
   # With target as prediction, target distance is zero and the normalized relative margin is one.
   # With the opposite as prediction the sign changes. Identical outputs cannot pass on both sides.
   d1=float(sep.mean());d0=float(np.abs(gt-gt).mean())
   assert (d1-d0)/d1==1 and (d0-d1)/d1==-1
   return len(ix)
 result={}
 cv2.setNumThreads(1)
 with ThreadPoolExecutor(16)as pool:
  for ph in ['testC','keys']if SHIFT else['val','testA','testB','testC','keys','tiny']:
   q=choose(rows,ph)
   sides=Counter()
   for v in pool.map(probe,q):sides.update(v)
   pairs=defaultdict(list)
   for r in q:
    if r.get('pair'):pairs[r['pair']].append(r)
   counts=list(pool.map(pair,pairs.values()))
   assert len(counts)=={'tiny':20,'keys':0,'val':144}.get(ph,1000)
   result[ph]=dict(pairs=len(counts),min_pixels=min(counts,default=None),**sides)
   print(ph,result[ph],flush=True)
 write(S/'data/references-all.json',result)
 assert not sum(v for z in result.values()for k,v in z.items()if k.endswith('.excluded')or k=='hands_unscorable'),result
def relight():
 from camera import camera
 controls=[]
 for river in [True,False]:
  for style in range(4):
   a,b=[camera(river,style,relight=flip)for flip in [False,True]]
   assert np.array_equal(a[:4],b[:4]) and a[7,3]==b[7,3]
   assert np.array_equal(a[9,[0,2,3]],b[9,[0,2,3]]) and not np.array_equal(a[4:9],b[4:9])
   controls.append(dict(river=river,style=style,base=a.tolist(),warm=b.tolist()))
 root=Path(os.environ['TMP2'])/'real'
 def one(r):
  d0,d1=[t/'frames'/r['uid']for t in (root,T)]
  a,b=[load(d/'objects.json')for d in [d0,d1]]
  assert a['alternatives']==b['alternatives']and a['scene']==b['scene']
  assert len(a['frames'])==len(b['frames'])==17
  assert a['id_sha256']==b['id_sha256'] and len(b['id_sha256'])==17
  assert all(v==w and h!=k for (v,h),(w,k)in zip(a['frames'],b['frames']))
  x,y=[cv2.imread(str(d/'0.jpg'))for d in [d0,d1]]
  return float(cv2.absdiff(x,y).mean())
 rows=read(W/'manifest.jsonl')
 with ThreadPoolExecutor(16)as pool:vals=list(pool.map(one,rows))
 assert np.min(vals)>3.
 result=dict(videos=len(vals),identical_id_channels=len(vals)*17,id_proof='SHA256 of all 640 x 640 object-ID rasters',matched_camera_and_surface=controls,paired_mae=np.quantile(vals,[0,.05,.5,.95,1]).tolist())
 write(S/'data/shift-only.json',result)
 print(result)
if __name__=='__main__':
 for cmd in sys.argv[1:]or(['align','recalibrate','relight']if SHIFT else ['align','all_frames','recalibrate']):
  assert cmd in ('align','all_frames','recalibrate','relight')
  globals()[cmd]()
