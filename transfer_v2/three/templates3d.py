from stages3d import *
from pathlib import Path
import cv2,os,json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
T=Path(os.environ['T']);W=T/'work';S=Path(os.environ['S'])
def get(r):
 p=T/'images'/(r['image']+'.jpg')
 if not p.exists():return None
 rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
 return cv2.resize(rgb,(320,320),interpolation=cv2.INTER_AREA)
def fit():
 sets=defaultdict(list)
 for r in map(json.loads,open(W/'new.jsonl')):
  g=r['game'];j=r['s'][0]
  if len(sets[g,j])>=12:continue
  x=get(r)
  if x is None:continue
  sets[g,j].append(x[head_indices(g)][j])
 bank={}
 for g in [D,F]:
  n=35 if g==D else 21
  t=np.stack([np.median(sets[g,j],axis=0)for j in range(n)])
  if g==F:t=np.concatenate([t,np.repeat(np.median(t[:7],0)[None],5,axis=0)],axis=0)
  if os.getenv('REAL_STAGE')=='1':
   # The photographed backgrounds vary. Use a high-contrast orange core of the helmet.
   # All reference colors come from the same twelve training pictures at each position.
   yy,xx=np.indices((14,13));core=((yy>=1)&(yy<=7)&(np.abs(xx-6)<=3)).ravel()
   sample=t[:,core].reshape(-1,3)
   swatch=np.array([np.quantile(sample[:,c],q)for c,q in enumerate((.9,.5,.1))])
   print('training helmet core',g,swatch,flush=True)
   t[:]=np.median(t,axis=0)
   t[:,core]=swatch
  bank[g]=t.astype('f')
 np.savez(W/'templates.npz',**bank)
 print('templates',len(sets),min(map(len,sets.values())),flush=True)
 return bank
def test(bank):
 rows=list(map(json.loads,open(W/'dev.jsonl')))
 def one(r):
  p=detect(get(r),r['game'],bank)
  truth=proj(plane(r['game'],r['s'][0]))/2
  return float(np.linalg.norm(p-truth))
 with ThreadPoolExecutor(10)as pool:err=list(pool.map(one,rows))
 print('dev',len(err),sum(e<1for e in err),round(sum(err)/len(err),4),flush=True)
 assert np.mean(np.array(err)<=1)>.99
if __name__=='__main__':test(fit())
