"""Two-block minibatches. All variants use identical samples, noise, routes and loss maps."""
from cache import *
from featspec import specs,arrays
import flatdisk
from latents import training,maps
from conditioning import which,native,kind,event_only
from motion import segment
from collections import deque,defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from contextlib import suppress
import time,sys
from minibatch import select,TOTAL,LOCAL,CLIPS,FRESH,REPLAY
def plan_step(rows):
 anchors=json.load(open(out/'anchors.json'))
 acts=torch.zeros(len(rows),2,dtype=torch.long)
 steps={k:i for i,k in enumerate(A)}
 acts=torch.tensor([[steps[a] for a in r['actions']]for r in rows])
 routes=np.zeros((len(rows),2,5,2),'f')
 # Only use measured image locations and the requested actions.
 cache={}
 for i,r in enumerate(rows):
  p=tuple(anchors[r['image']]);key=(r['game'],*p,*r['actions'])
  if key not in cache:cache[key]=segment(r,p)
  routes[i]=cache[key]
 np.savez(T/'gen/plan.npz',act=F.one_hot(acts,6).bool().numpy(),route=routes,xy=np.array([r['xy'] for r in rows],'f'))
def pin(shape):return torch.empty(shape,dtype=BF,pin_memory=True)
def arr(t):return t.view(torch.int16).numpy()
class Read:
 def __init__(self,bank):
  n=bank.micro
  self.z=pin((n,5,40,40,48));self.az=arr(self.z)
  if which!='pure':
   self.e=pin((n,*bank.e.shape[1:]));self.ae=arr(self.e)
   if not event_only:
    self.v=flatdisk.pinned((n,*bank.v.shape[1:]));self.av=arr(self.v)
  self.sent=None
 def load(self,bank,ix):
  # Pinned pages must not be refilled until their asynchronous GPU copies have completed.
  if self.sent is not None:self.sent.synchronize()
  self.idx=ix
  def copy(span):
   for i in span:
    a,b=bank.iz[ix[i]]
    self.az[i,:3]=bank.z[a];self.az[i,3:]=bank.z[b,1:]
    if which!='pure':
     v,e=bank.ifeat[ix[i]]
     if event_only:
      self.ae[i]=bank.e[e]
      continue
     if bank.reader is None:self.av[i]=bank.v[v]
     else:
      # Read one full contiguous row directly into pinned buffers. Handle short preadv without ever serving a partial tile.
      view=memoryview(self.av[i]).cast('B')
      offset=int(v)*bank.v.strides[0]
      assert len(view)==bank.v.strides[0]
      while len(view):
       n=os.preadv(bank.reader,[view],offset)
       if n<=0:raise EOFError((v,offset))
       offset+=n;view=view[n:]
     self.ae[i]=bank.e[e]
  list(bank.workers.map(copy,np.array_split(np.arange(len(ix)),bank.threads)))
  return self
 def stage(self,b):
  with torch.cuda.stream(b.stream):
   ix=torch.as_tensor(self.idx,device='cuda');z=self.z.cuda(non_blocking=True)
   act=b.act[ix]
   out=[z[:,:3],b.rules[ix] if which=='pure' else act,act,b.xy[ix],b.route[ix],b.weight[ix],z[:,3:]]
   if which!='pure':
    mem=self.e.cuda(non_blocking=True) if event_only else torch.cat([self.v.cuda(non_blocking=True),self.e.cuda(non_blocking=True)],dim=3 if native else 2)
    if event_only:assert mem.shape[3 if native else 2]==2 and not hasattr(self,'v')
    out.append((mem,None))
   self.sent=b.stream.record_event()
  torch.cuda.current_stream().wait_event(self.sent)
  for t in out:
   if torch.is_tensor(t):t.record_stream(torch.cuda.current_stream())
   else:t[0].record_stream(torch.cuda.current_stream())
  return tuple(out)
class Bank:
 def __init__(self,micro,tiny=False):
  self.micro=micro;self.tiny=tiny
  self.rows=rows=training()
  assert all(r['block']==i%2 and r['clip']==rows[i//2*2]['clip']for i,r in enumerate(rows))
  self.n=len(rows)//2
  self.old=np.array([i for i,r in enumerate(rows[::2]) if r.get('legacy')],dtype=np.int64)
  self.fresh=np.array([i for i,r in enumerate(rows[::2]) if not r.get('legacy')],dtype=np.int64)
  if os.getenv('WORLD3D')!='1':
   assert len(self.fresh)==48000 and len(self.old)==26800 and not tiny
  if tiny:
   # Exactly 50 per main game, selected before training.
   self.fresh=np.array([i for g in ('dock','ferry_npc')for i in [j for j in self.fresh if rows[j*2]['game']==g][:50]])
   self.old=np.empty(0,'i');assert len(self.fresh)==100
  self.reader=None
  self.stream=torch.cuda.Stream()
  self.threads=int(os.getenv('IO_THREADS','3'))
  self.workers=ThreadPoolExecutor(self.threads)
  self.pool=ThreadPoolExecutor(1)
  self.q=deque();self.free=deque()
  p=T/'gen'
  assert (p/'vae.ready').exists()
  self.z=maps()[1];self.iz=np.load(p/'zindex.npy')
  data=np.load(p/'plan.npz')
  self.act,self.route,self.xy=[torch.from_numpy(data[k]).cuda()for k in ['act','route','xy']]
  self.weight=torch.from_numpy(np.load(p/'effects.npy')).cuda()
  if which=='pure':
   from baseline import rules_for
   self.rules=rules_for(rows).cuda()
  else:
   assert (T/'features'/TASK/'ready.json').exists()
   if event_only:
    from featspec import events
    self.e,self.done=events(TASK,kind)
   else:self.v,self.e,self.done=arrays(TASK,kind)
   self.ifeat=np.load(T/'features/index.npy')
   assert self.done.all()
   if not event_only and os.getenv('READ_FULL_ROWS','1')=='1':
    direct=os.getenv('DIRECT_FEATURES','1')=='1'
    self.reader=flatdisk.open_at(self.v.filename,os.O_RDONLY,direct)
    # Verify the actual pinned-memory read against the stored BF16 feature row.
    test=flatdisk.pinned(self.v.shape[1:])
    j=len(self.v)//2
    flatdisk.fill(self.reader,self.v.strides[0]*j,arr(test))
    assert np.array_equal(arr(test),self.v[j])
    del test
  self.free=deque(Read(self)for _ in range(int(os.getenv('STAGING','4'))))
 def entries(self,start,end,rank):
  for step in range(start+1,end+1):
   order=select(step,self.fresh,self.old,rank,self.tiny)
   for j in range(0,LOCAL,self.micro):yield order[j:j+self.micro]
 def advance(self):
  while self.free:
   try:ix=next(self.entries_iter)
   except StopIteration:break
   tile=self.free.popleft();self.q.append(self.pool.submit(tile.load,self,ix))
 def start(self,start,end,rank):
  self.entries_iter=self.entries(start,end,rank);self.advance()
 def batch(self):
  t=self.q.popleft().result()
  result=t.stage(self)
  self.free.append(t);self.advance()
  return result
 def close(self):
  self.pool.shutdown();self.workers.shutdown()
  if self.reader is not None:os.close(self.reader);self.reader=None
if __name__=='__main__':
 rows=training()
 for s in range(1,5001):
  if os.getenv('WORLD3D')=='1':break
  ix=np.concatenate([select(s,np.arange(48000),np.arange(48000,74800),k)for k in range(6)])
  assert len(ix)==len(set(ix))==TOTAL and (ix>=96000).sum()==REPLAY*2
  assert np.all(ix[::2]+1==ix[1::2])
 print('sampler pass',len(rows),flush=True)
 plan_step(rows)
 print('fixed trajectories ready',flush=True)
