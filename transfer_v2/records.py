from mixed_data import *
import torch
B=int(os.getenv('MICRO','8'))
RIGROUP=np.array([next((r['group'] for rows in CAT.values() for r in rows if r['ri']==i),'A') for i in range(len(rules))])
class Bank:
 def __init__(self,split):
  self.split=split
  names=['new','train'] if split=='mix' else [split]
  self.arr=[];short=[];self.sources=[];self.index=[];self.ranges=[];self.pools=[];self.qpools={}
  off=0
  for name in names:
   old=name in ['train','val','test']
   d=dict(np.load((OS if old else S)/'data'/(name+'.npz')))
   self.arr.append(np.load((OT if old else T)/(name+'.npy'),mmap_mode='r'))
   n=len(d['y']);a=np.arange(off,off+n);self.ranges.append(a)
   self.sources.extend([len(self.arr)-1]*n);self.index.extend(d['ii'])
   if old:d.update(pre=np.full((n,NS),-100,'b'),post=np.full((n,42,NS),-100,'b'))
   short.append(d);off+=n
  for k in ('y','gi','ri','pre','post'):setattr(self,k,np.concatenate([d[k]for d in short]))
  self.ri=self.ri.astype('int64');self.y=self.y.astype('int32');self.groups=RIGROUP[self.ri]
  self.y1=np.repeat(self.y[:,:6],6,axis=1);self.valid=self.y[:,6:]>=0
  self.pos=(self.y1>0)|(self.y[:,6:]>0)
  self.w=np.zeros(self.y.shape,dtype=np.float32)
  before=np.concatenate([np.repeat(self.pre[:,None],6,axis=1),np.repeat(self.post[:,:6],6,axis=1)],axis=1)
  self.change=self.post!=before
  self.sw=np.zeros(self.post.shape,'f')
  for rge in self.ranges:
   pools={}
   for r in np.unique(self.ri[rge]):
    ids=rge[self.ri[rge]==r];pools[r]=ids
    for k,off in enumerate([0,6]):
     v=self.valid[ids] if k else self.y[ids,:6]>=0
     p=self.pos[ids] if k else self.y[ids,:6]>0
     w=np.zeros(v.shape)
     for sel in [v&p,v&~p]:
      if sel.any():w[sel]=.5/sel.sum()
     w*=([.25,.75][k]*len(ids)/w.sum())
     self.w[ids,off:off+w.shape[1]]=w
   self.pools.append(pools)
   for g in np.unique(self.gi[rge]):
    ids=rge[self.gi[rge]==g]
    v=self.post[ids]>=0
    if not v.any():continue
    # Equal mass on changed and maintained targets, normalized per game and field.
    change=self.change[ids];w=np.zeros(v.shape,'f')
    for m in [v&change,v&~change]:
     w+=m/np.maximum(1,m.sum(axis=(0,1),keepdims=True))
    w/=np.maximum(1e-9,w.sum(axis=(0,1),keepdims=True))
    self.sw[ids]=w*(len(ids)/NS)
  self.w[:,6:]*=.5
  self.w[:,:6]+=self.w[:,6:].reshape(-1,6,6).sum(2)
  assert np.array_equal(self.w>0,self.y>=0)
  if split=='mix':
   assert set(self.groups)=={'A','B'}
   self.tasks=[{g:sorted([r for r in pool if G.index(rules[r][0])==g])for g in range(4)}for pool in self.pools]
 def get(self,ix):
  x=np.stack([self.arr[self.sources[i]][self.index[i]]for i in ix])
  return torch.from_numpy(x).cuda(),torch.from_numpy(self.ri[ix]).cuda()
 def choices(self,rng,i,step):
  old=int((i+step)%4==0)
  g=(i//4+step//4)%4 if old else 1+(i//4+i+step)%2
  pool=self.tasks[old][g];r=pool[rng.integers(len(pool))]
  return old,r,self.pools[old][r]
 def order(self,step,rank,count=B):
  rng=np.random.default_rng(1214+step);ids=[]
  for i in range(count*6):
   _,r,pool=self.choices(rng,i,step)
   ids.append(pool[rng.integers(len(pool))])
  return np.array(ids[rank*count:(rank+1)*count])
 def scores(self,p,states=None):
  exact=p==self.y;d={};extra={}
  for gr in sorted(set(self.groups)):
   for i,g in enumerate(G):
    ids=(self.gi==i)&(self.groups==gr)
    if not ids.any():continue
    for k in (1,2):
     ok=exact[:,:6] if k==1 else (exact[:,6:]&np.repeat(exact[:,:6],6,axis=1))
     valid=(self.y[:,:6]>=0 if k==1 else self.valid)&ids[:,None]
     pos=self.y[:,:6]>0 if k==1 else self.pos
     a,b=[float(ok[m].mean()) for m in (valid&pos,valid&~pos)]
     d[gr+'/'+g+str(k)]=dict(n=int(valid.sum()),balanced=(a+b)/2,positive=a,negative=b,raw=float(ok[valid].mean()))
    if states is not None and g in STATES:
     for j,field in enumerate(STATES[g]):
      target=self.post[ids,:,j];pred=states[ids,:,j];v=target>=0
      if not v.any():continue
      f1=[]
      for k in (0,1):
       a=(pred==k)&v;b=target==k
       f1.append(2*int((a&b).sum())/max(1,int(a.sum()+b.sum())))
      stats={'macro_f1':sum(f1)/2}
      for key,sel in [('all',v),('change',v&self.change[ids,:,j]),('hold',v&~self.change[ids,:,j])]:
       stats[key]=[int((pred[sel]==target[sel]).sum()),int(sel.sum())]
      extra[gr+'/'+g+'/'+field]=stats
  return dict(events=d,states=extra)
def minimum(groups):
 return min(min(v['balanced'],v['raw'])for d in groups.values()for v in d['events'].values())
def status(groups):
 return {k:{j:round(v['balanced'],4)for j,v in d['events'].items()} for k,d in groups.items()}
