"""Fit ordinary L1 RGB templates using only training-state crops.
No new detector, coordinate input, or inference model. The features and matching function are frozen.
"""
from templates3d import *
from references import rgb
from pathlib import Path
import hashlib,time,shutil
root=T/'locator-generator'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_data():
 assert S.name=='real' and os.environ['REAL_STAGE']=='1' and not (S/'us/done.json').exists()
 inputs={}
 train={r['uid']:r for r in map(json.loads,open(W/'train.jsonl'))}
 assert len(train)==20000 and all(r['group']=='A'for r in train.values())
 count=0
 for b in map(json.loads,open(W/'blocks.jsonl')):
  if b['split']!='train':continue
  g=b['game'];k=b['image'];j=b['block'];assert j in (0,1) and b['clip'] in train
  p=np.asarray(b['xy'][0])*320;delta=np.linalg.norm(lattice(g)[1]-p,axis=1)
  assert min(delta)<.001
  index=int(np.argmin(delta));count+=1
  assert k not in inputs or inputs[k][:2]==(g,index)
  inputs[k]=(g,index,T/'frames'/b['clip']/f'{j*8}.jpg')
 assert count==40000 and len(inputs)==27784
 print('Training pictures',len(inputs),flush=True)
 return inputs
def observe(g,inp):
 slots=[(i,p)for game,i,p in inp.values()if game==g]
 points=head_indices(g)
 def patches(item):
  idx,p=item
  return cv2.resize(rgb(p),(320,320),interpolation=cv2.INTER_AREA)[points]
 x=np.empty((len(slots),len(points[0]),182,3),'u1')
 with ThreadPoolExecutor(10)as pool:
  for i,v in enumerate(pool.map(patches,slots)):x[i]=v
 y=np.array([i for i,p in slots])
 assert set(np.unique(y))==set(range(len(points[0])))
 return x.reshape(len(x),x.shape[1],-1),y
def calibrate(g,x,y,bank):
 # Fit each camera coordinate using the same L1 objective used at inference.
 # Increase the distance to the closest competing location when the gap is below 5 intensity units.
 # Keep the original bank as reference. The decision rule does not change.
 count=len(y);ids=np.arange(count)
 # Every entry, including each place on the departing boat, is fitted from A only.
 template=np.stack([np.median(x[y==j,j],axis=0)for j in range(x.shape[1])]).astype('f')
 assert template.shape==bank[g].reshape(x.shape[1:]).shape
 def distances(a):return np.abs(a.astype('f')-template).mean(-1)
 hist=[]
 chunks=np.array_split(x,64)
 with ThreadPoolExecutor(8)as pool:
  for iteration in range(33):
   errs=np.concatenate(list(pool.map(distances,chunks)))
   own=errs[ids,y];errs[ids,y]=np.inf
   other=errs.argmin(1);gap=errs[ids,other]-own
   m=gap<5.
   hist.append(dict(iteration=iteration,bad=int((gap<=0).sum()),active=int(m.sum()),minimum=float(gap.min())))
   if iteration%8==0:print('Training gaps',g,hist[-1],flush=True)
   if not m.any()or iteration==32:break
   grad=np.zeros_like(template)
   scale=np.maximum(0,np.minimum(30,5.-gap[m]))[:,None]
   for factor,index in [(1.,y[m]),(-1.,other[m])]:
    direction=np.sign(template[index]-x[ids[m],index])
    np.add.at(grad,index,factor*scale*direction)
   peak=np.max(np.abs(grad),axis=1,keepdims=True)
   template=np.clip(template-4.*(1.-iteration/40.)*grad/np.maximum(1,peak),0.,255.)
 return template.reshape(bank[g].shape),hist
def dev(bank):
 data=list(map(json.loads,open(W/'dev.jsonl')))
 def observe(r):
  g=r['game'];err=np.linalg.norm(detect(get(r),g,bank)-proj(plane(g,r['s'][0]))/2)
  return g,int(err<=1)
 with ThreadPoolExecutor(10)as pool:vals=list(pool.map(observe,data))
 return {g:[sum(v for k,v in vals if k==g),sum(1 for k,v in vals if k==g)]for g in (D,F)}
def save():
 root.mkdir(exist_ok=True)
 for k in ['templates.npz','anchors.json','detector.json']:
  path=root/('prior-'+k)
  if not path.exists():shutil.copyfile(S/'data'/k,path)
 bank=dict(np.load(root/'prior-templates.npz'));inputs=read_data()
 doc=dict(version=1,method='L1 templates. A only, generator training starts. At most 32 full-batch steps, target margin 5, peak intensity change 4 decreasing linearly, no architecture changes.',inputs={k:digest(W/k)for k in ['train.jsonl','blocks.jsonl','dev.jsonl']},data_count=len(inputs),before_sha=digest(root/'prior-templates.npz'),before_dev=dev(bank),train={})
 new={}
 for g in (D,F):
  x,y=observe(g,inputs)
  new[g],hist=calibrate(g,x,y,bank)
  doc['train'][g]=dict(n=len(y),samples=np.bincount(y).tolist(),history=hist)
  del x,y
 doc['after_dev']=dev(new)
 f=root/'fit.npz';np.savez(f,**new);doc['after_sha']=digest(f)
 print('Comparison',doc['before_dev'],doc['after_dev'],flush=True)
 (root/'calibration.json').write_text(json.dumps(doc,indent=1))
if __name__=='__main__':save()
