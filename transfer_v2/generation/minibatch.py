"""Identical whole-video sampling policy for pure, native EV, and both projected EV designs."""
import numpy as np,os
WORLD=6
TOTAL=int(os.getenv('GEN_BLOCKS','192'))
assert TOTAL in (192,576)
LOCAL=TOTAL//WORLD
CLIPS=TOTAL//2
FRESH=CLIPS*3//4
REPLAY=CLIPS//4
from functools import lru_cache
@lru_cache(6)
def order(n,k,pool):
 # Concatenate shuffled epochs. If the join falls inside an update, the first
 # slots of the next permutation cannot repeat entries already in that update.
 rng=np.random.default_rng(909013+pool)
 index=np.empty(5000*k,dtype=np.int32)
 for i in range(0,len(index),n):
  perm=rng.permutation(n)
  end=min(len(index),i+n)
  left=i%k
  if left:
   old=index[i-left:i]
   conflict=np.isin(perm[:k-left],old)
   if conflict.any():
    bad=np.flatnonzero(conflict)
    alt=np.flatnonzero(~np.isin(perm[k-left:],old))[:len(bad)]+k-left
    perm[bad],perm[alt]=perm[alt].copy(),perm[bad].copy()
  index[i:end]=perm[:end-i]
 return index.reshape(5000,k)
def select(step,n,old,rank,tiny=False):
 assert 0<=rank<WORLD
 rng=np.random.default_rng(91031+step)
 if tiny:
  ids=np.concatenate([rng.permutation(n) for _ in range((CLIPS-1+len(n))//len(n))])[:CLIPS]
 elif TOTAL==192:
  j=(step-1)%5000
  if len(old):
   a=n[order(len(n),FRESH,0)[j]]
   b=old[order(len(old),REPLAY,1)[j]]
   ids=rng.permutation(np.r_[a,b])
  else:ids=n[order(len(n),CLIPS,2)[j]]
 elif len(old):
  a=rng.choice(n,FRESH,replace=False);b=rng.choice(old,REPLAY,replace=False)
  ids=rng.permutation(np.r_[a,b])
 else:ids=rng.choice(n,CLIPS,replace=False)
 ix=ids[(LOCAL//2)*rank:(LOCAL//2)*(rank+1)]
 return (2*ix[:,None]+np.arange(2)).reshape(-1)
