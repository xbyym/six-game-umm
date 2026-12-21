from pathlib import Path
import os,sys,json,cv2
from concurrent.futures import ThreadPoolExecutor
import numpy as np
cv2.setNumThreads(1)
T=Path(os.environ['T']);W=T/'work'
assert os.environ['WORLD3D']=='1'
def calc(r):
 d=T/'frames'/r['uid']
 mask=np.zeros((4,40,40),'uint8')
 for f in d.glob('*.jpg'):
  if f.stem.isdigit():continue
  j=int(f.stem[0]);gt=cv2.imread(str(d/f'{j*4+4}.jpg'));alt=cv2.imread(str(f))
  m=(cv2.absdiff(gt,alt).sum(-1)>60).astype('f')
  z=m.reshape(40,16,40,16).mean((1,3))
  np.maximum(mask[j],(np.minimum(1,z*12)*255).astype('uint8'),out=mask[j])
 return mask
rows=list(map(json.loads,open(W/'train.jsonl')))
with ThreadPoolExecutor(18)as pool:
 mask=np.stack(list(pool.map(calc,rows))).reshape(-1,2,40,40)
assert (mask.max((2,3))>0).sum()>1000
np.save(W/'roi.npy',mask)
print('3D ROI',mask.shape,(mask.max((2,3))>0).sum())
