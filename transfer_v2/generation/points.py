"""Image-only foot detector calibrated on the initial images of the 96 training demonstrations."""
import numpy as np,json,cv2,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
groot=Path(os.environ['GWORK'])
tmp=Path(os.environ['T'])
def frame(uid,i=0):
 x=cv2.imread(str(tmp/'frames'/uid/f'{i}.jpg'))
 return cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2RGB),(320,320),interpolation=cv2.INTER_CUBIC)
def crop(x,pos):
 a,b=np.rint(pos).astype(int)
 return x[b-32:b+8,a-20:a+20]
def grid(g):
 # Visible screen geometry from rendering (pixels at 320). No information about traversable cells.
 if g=='ruins':return (320*132/672,320*147/672),(320*68/672,320*68/672),(7,7)
 y={'iris_dual':173,'dock':172,'ferry_npc':329}[g]
 return (320*106/836,320*(139+y*362/470)/640),(320*104/836,320*(56 if g=='ferry_npc' else 62)*362/470/640),(7,3 if g=='ferry_npc' else 5)
def boxes(g):
 anchor,delta,dims=grid(g)
 xy=np.indices(dims).reshape(2,-1).T*delta+anchor
 if g=='ferry_npc':
  boat=xy[::3].copy();boat[:,1]=(139+143*362/470)/2
  xy=np.concatenate((xy,boat))
 return xy
def templates():
 if os.getenv('WORLD3D')=='1':
  if os.getenv('SOURCE_TRAJECTORY')=='1':
   assert os.getenv('REAL_STAGE')=='1' and os.getenv('FROZEN_SOURCE_3D')=='1'
   p=Path(os.environ['SAVE2'])/('real'if os.getenv('RELIGHT_STAGE')=='1'else'three')/'data'/'templates.npz'
  else:p=groot/'templates.npz'
  return dict(np.load(p))
 return {k:v[:,6:33,12:28].astype(np.float32).reshape(len(v),-1) for k,v in np.load(groot/'templates.npz').items()}
def locate(im,g,bank):
 if os.getenv('WORLD3D')=='1':
  from stages3d import detect
  return detect(im,g,bank)
 if im.shape[:2]!=(320,320):im=cv2.resize(im,(320,320),interpolation=cv2.INTER_CUBIC)
 xy=boxes(g)
 x=np.asarray([crop(im,p)[6:33,12:28] for p in xy],dtype='f').reshape(len(xy),-1)
 t=bank[g]
 d=(x*x).sum(-1)[:,None]+(t*t).sum(-1)[None,:]-2*x@t.T
 return xy[d.min(-1).argmin()]
if __name__=='__main__':
 blocks=list(map(json.loads,open(groot/'blocks.jsonl')))
 temp={}
 for r in blocks:
  if (r['tiny'] and r['block']==0) or (r['game']=='ferry_npc' and r['split']=='train' and r['xy'][0][1]<.4 and len(temp.get('ferry_npc',{}))<48):
   assert r['split']=='train'
   temp.setdefault(r['game'],{})[r['image']]=crop(frame(r['clip'],r['block']*8),np.array(r['xy'][0])*320)
 np.savez(groot/'templates.npz',**{k:np.stack(list(x.values())) for k,x in temp.items()})
 bank=templates()
 rows=[r for r in blocks if r['split']=='train' or r['block']==0]
 unique={r['image']:r for r in rows}
 def get(r):return locate(frame(r['clip'],r['block']*8),r['game'],bank).tolist()
 with ThreadPoolExecutor(12) as pool:pts=dict(zip(unique,pool.map(get,unique.values())))
 for split in ['train','val','test']:
  for g in bank:
   err=np.array([np.linalg.norm(pts[r['image']]-np.array(r['xy'][0])*320) for r in rows if r['game']==g and r['split']==split])
   print(split,g,len(err),int((err>1).sum()),round(float(err.mean()),3))
 (groot/'anchors.json').write_text(json.dumps(pts))
