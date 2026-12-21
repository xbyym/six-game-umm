"""Same minibatches as datafeed.Bank. The additional payload is exactly two categorical IDs per block."""
from commonp import *
import torch
import datafeed as df
from latents import shape
from collections import deque
class PairRead:
 def __init__(self,bank):
  self.z=df.pin((bank.micro,5,40,40,48));self.az=df.arr(self.z)
  self.sent=None
 def load(self,b,ix):
  if self.sent is not None:self.sent.synchronize()
  self.idx=ix
  def copy(span):
   for j in span:
    first,last=b.iz[ix[j]]
    self.az[j,:3]=b.z[first];self.az[j,3:]=b.z[last,1:]
  list(b.workers.map(copy,np.array_split(np.arange(len(ix)),b.threads)))
  return self
 def stage(self,b):
  with torch.cuda.stream(b.stream):
   ix=torch.as_tensor(self.idx,device='cuda')
   z=self.z.cuda(non_blocking=True);act=b.act[ix]
   out=(z[:,:3],act,act,b.xy[ix],b.route[ix],b.weight[ix],z[:,3:],(b.ids[ix],None))
   self.sent=b.stream.record_event()
  active=torch.cuda.current_stream()
  active.wait_event(self.sent)
  for v in out:
   (v if torch.is_tensor(v)else v[0]).record_stream(active)
  return out
class Bank(df.Bank):
 def __init__(self,micro,tiny=False):
  self.micro=micro;self.tiny=tiny
  label=os.environ['P0_TAG']
  assert micro==32 and not tiny and not extra and label in trained and not(T/'features').exists()
  sel=read(data/('predicted.json' if label=='pred' else 'checks.json'))
  assert sel[label]==digest(data/(label+'.i16'))
  ids=np.fromfile(data/(label+'.i16'),'<i2').reshape(40000,2)
  assert ids.min()>=0 and ids.max()<len(codes)
  self.ids=torch.from_numpy(ids.astype('i8')).cuda()
  self.n=20000;self.old=np.empty(0,'i8');self.fresh=np.arange(self.n)
  self.stream=torch.cuda.Stream()
  self.reader=None
  self.threads=int(os.getenv('IO_THREADS','3'))
  self.workers=ThreadPoolExecutor(self.threads)
  self.pool=ThreadPoolExecutor(1)
  self.q=deque()
  p=T/'gen';assert(p/'vae.ready').exists()
  nz=len(np.load(p/'zjobs.npy'))
  self.z=np.memmap(p/'targets.bf16',mode='r',dtype='<i2',shape=(nz,*shape))
  self.iz=np.load(p/'zindex.npy')
  plan=np.load(p/'plan.npz')
  self.act,self.route,self.xy=[torch.from_numpy(plan[t]).cuda()for t in ['act','route','xy']]
  self.weight=torch.from_numpy(np.load(p/'effects.npy')).cuda()
  assert len(self.iz)==len(self.act)==len(self.ids)==len(self.weight)
  self.order=np.fromfile(data/'sampler.i32',dtype='<i4').reshape(5000,6,32)
  self.free=deque(PairRead(self)for _ in range(int(os.getenv('STAGING','4'))))
 def entries(self,start,end,rank):
  for step,ix in enumerate(super().entries(start,end,rank),start+1):
   assert np.array_equal(self.order[step-1,rank],ix)
   yield ix
