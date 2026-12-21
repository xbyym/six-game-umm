"""Decode and hash both sides, including the legacy split, so re-encoding cannot hide duplicate pixels."""
import os,hashlib,json,cv2,itertools,time
from pathlib import Path
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
T,S,O,W=map(lambda k:Path(os.environ[k]),('T','S','OT','GWORK'))
stash=T/'decoded';stash.mkdir(exist_ok=True)
def digest(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()
def run():
 sets=defaultdict(set)
 for tag,group in [('new','train'),('dev','val'),('blind','test')]:
  sets['under_new',group].update((S/'data'/(tag+'.sha256')).read_text().splitlines())
 for tag in ('train','val','test'):
  p=Path(os.environ['TMP2'])/'decoded'/('old-'+tag+'.txt')
  a=np.load(O/(tag+'.npy'),mmap_mode='r')
  assert a.shape[1:]==(640,640,3) and a.dtype==np.uint8
  if not p.exists():
   with ThreadPoolExecutor(7)as pool:
    # New UMM image SHA-256 values use cv2 BGR. Reverse the stored RGB order first.
    hashes=list(pool.map(lambda i:digest(cv2.cvtColor(a[i],cv2.COLOR_RGB2BGR)),range(len(a))))
   p.write_text('\n'.join(hashes))
  sets['under_old',tag].update(p.read_text().splitlines())
  print('old',tag,len(sets['under_old',tag]),flush=True)
 unique={}
 for r in map(json.loads,open(W/'blocks.jsonl')):
  typ='gen_old'if r.get('legacy')else 'gen_new'
  split='val' if r['split'] in ('val','oldval') else ('train' if r['split']=='train'else 'test')
  unique[typ,split,r['image']]=r
 def read(row):
  p=(O if row.get('legacy')else T)/'frames'/row['clip']/(str(row['block']*8)+'.jpg')
  im=cv2.imread(str(p));assert im.shape==(640,640,3)
  return digest(im)
 with ThreadPoolExecutor(10)as pool:
  for j,(ix,h)in enumerate(zip(unique.keys(),pool.map(read,unique.values()))):
   sets[ix[:2]].add(h)
   if j%15000==0:print('decoded',j,len(unique),flush=True)
 collisions={' / '.join([*a,*b]):len(sets[a]&sets[b])for a,b in itertools.combinations(sorted(sets),2)if a[-1]!=b[-1]}
 result=dict(method='SHA256 decoded BGR 640x640 frames 0 and 8 and all UMM input images',unique={'/'.join(k):len(v)for k,v in sets.items()},cross=collisions)
 (S/'data/pixel_intersection.json').write_text(json.dumps(result,indent=1))
 print('cross-partition matches',[(k,v)for k,v in collisions.items()if v],flush=True)
if __name__=='__main__':run()
