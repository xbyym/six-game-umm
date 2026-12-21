"""Refit the same training-only importance maps on old and new clips, once for all branches."""
from latents import *
import torch
from collections import defaultdict
def main():
 torch.set_num_threads(12);ts=time.time()
 assert (D/'vae.ready').exists()
 rows=training();m=np.load(W/'roi.npy',mmap_mode='r')
 assert m.shape==(len(rows),2,40,40)
 groups=defaultdict(list)
 for i,r in enumerate(rows):groups[(r['image'],*r['actions'])].append(i)
 swaps=np.array([(a,b) for ids in groups.values() for a in ids for b in ids if a!=b and rows[a]['rule']!=rows[b]['rule']],dtype='int64')
 print('pairs',len(swaps),flush=True)
 jobs,z,done=maps()
 mask=torch.zeros((len(rows),2,40,40),dtype=torch.float32)
 ix=np.load(D/'zindex.npy')[:,1]
 for j in range(0,len(swaps),384):
  ia,ib=swaps[j:j+384].T
  a,b=[torch.from_numpy(z[ix[k],1:]).view(torch.bfloat16).float()for k in (ia,ib)]
  diff=((a-b).abs().mean(-1)/.18).clamp_(0,1).square_()
  mask.index_reduce_(0,torch.from_numpy(ia),diff,reduce='amax',include_self=True)
  if j%11520==0:print(j,len(swaps),round(time.time()-ts,1),flush=True)
 mask.add_(torch.from_numpy(np.asarray(m)).float()/255.).clamp_max_(1.)
 assert mask.isfinite().all()
 np.save(D/'effects.npy',mask.numpy())
 print('maps ready',list(mask.shape),int((mask.amax((-2,-1))>0).sum()),flush=True)
if __name__=='__main__':main()
