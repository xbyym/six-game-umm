"""Lossless BF16 storage. Duplicate pixel sequences share an encoding."""
import os,sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
T,W,S,OT=[Path(os.environ[k])for k in ('T','GWORK','S','OT')]
D=T/'gen';D.mkdir(exist_ok=True,parents=True)
shape=(3,40,40,48);bytes_z=int(2*np.prod(shape))
def training():
 return [r for r in map(json.loads,open(W/'blocks.jsonl')) if r['split']=='train']
def plan():
 rows=training()
 def hashes(r):
  if r.get('legacy'):return (r['image'],r['uid'])
  d=T/'frames'/r['clip'];first=r['block']*8
  images=[r['image']]+[hashlib.sha256((d/f'{first+k}.jpg').read_bytes()).hexdigest()for k in range(1,9)]
  return (r['image'],images[0] if len(set(images))==1 else hashlib.sha256(''.join(images).encode()).hexdigest())
 index={};jobs=[];ix=[];ts=time.time()
 with ThreadPoolExecutor(10)as pool:
  for i,(a,b)in enumerate(pool.map(hashes,rows)):
   for k,val in enumerate([a,b]):
    if val not in index:
     index[val]=len(index)
     jobs.append([i,k,bool(rows[i].get('legacy'))])
   ix.append([index[a],index[b]])
   if i%10000==0:print('dedup',i,len(rows),len(index),round(time.time()-ts,1),flush=True)
 assert np.all(np.asarray(ix)>=0)
 stats=Counter(('legacy-'if old else 'new-')+('target'if k else 'start')for i,k,old in jobs)
 print('latent plan',stats,flush=True)
 meta=json.dumps(dict(counts=stats,unique=len(index),size=len(index)*bytes_z,manifest=hashlib.sha256((W/'blocks.jsonl').read_bytes()).hexdigest()))
 if (D/'zmeta.json').exists():assert json.loads((D/'zmeta.json').read_text())==json.loads(meta)
 np.save(D/'zindex.npy',np.asarray(ix,dtype='int64'));np.save(D/'zjobs.npy',np.asarray(jobs,dtype='int64'))
 for name,size in [('targets.bf16',bytes_z*len(index)),('latent-status.u8',len(index))]:
  path=D/name
  if not path.exists():
   with path.open('wb') as f:f.truncate(size)
  assert path.stat().st_size==size
 (D/'zmeta.json').write_text(meta)
def maps():
 jobs=np.load(D/'zjobs.npy')
 z=np.memmap(D/'targets.bf16',mode='r+',dtype=np.int16,shape=(len(jobs),*shape))
 done=np.memmap(D/'latent-status.u8',mode='r+',dtype='uint8')
 return jobs,z,done
def legacy():
 import torch
 torch.set_num_threads(1)
 jobs,z,done=maps()
 inds=np.where((jobs[:,2]==1)&(done==0))[0];rows=training();ts=time.time()
 for j,u in enumerate(inds):
  i,k,_=jobs[u];p=OT/'gen/latent'/(rows[i]['uid' if k else 'image']+'.pt')
  x=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
  assert x.dtype==torch.bfloat16 and x.shape==shape
  z[u]=x.view(torch.int16).numpy();done[u]=1
  if j%5000==0:print('legacy',j,len(inds),round(time.time()-ts,1),flush=True)
 z.flush();done.flush()
 print('old tiles ready',len(inds))
def new():
 from encode import getframe,holds,codec,encode
 import torch
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(2)
 jobs,z,done=maps()
 rows=training()
 model=codec()
 bs=int(os.getenv('VAE_MICRO','18'));ts=time.time()
 def read(u):
  i,k,_=jobs[u];r=rows[i]
  return getframe(r,0) if k==0 else np.stack([getframe(r,h)for h in range(9)])
 with ThreadPoolExecutor(6)as pool,torch.inference_mode():
  for typ in [0,1]:
   ids=np.flatnonzero((jobs[:,2]==0)&(jobs[:,1]==typ))[rank::6]
   ids=ids[done[ids]==0]
   print(rank,'start',typ,len(ids),flush=True)
   pending=[]
   for j in range(0,len(ids),bs):
    us=ids[j:j+bs]
    if not pending:pending=[pool.submit(read,u)for u in us]
    x=torch.from_numpy(np.stack([f.result()for f in pending])).cuda()
    pending=[pool.submit(read,u)for u in ids[j+bs:j+2*bs]]
    y=(holds(model,x)if typ==0 else encode(model,x)).contiguous().cpu()
    z[us]=y.view(torch.int16).numpy();done[us]=1
    if j%(bs*15)==0:print(rank,'vae',typ,j,len(ids),round(time.time()-ts,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
 done.flush()
 print(rank,'VAE complete',round(time.time()-ts,2),flush=True)
def check():
 jobs,z,done=maps()
 assert np.all(done==1),(int(done.sum()),len(jobs))
 assert np.load(D/'zindex.npy').max()==len(done)-1
 for i in range(0,len(jobs),192):
  a=z[i:i+192]
  assert np.all(np.any(a.reshape(len(a),-1)!=0,1))and not np.any((a&0x7f80)==0x7f80),i
 (D/'vae.ready').write_text(str(len(done)))
 print('all tensors complete, nonempty, finite',len(done))
if __name__=='__main__':
 for arg in sys.argv[1:]:{'plan':plan,'old':legacy,'new':new,'check':check}[arg]()
