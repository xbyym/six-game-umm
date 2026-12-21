"""Every query reads only this block's two-step K/V and all 310 local tokens."""
import numpy as np
import torch
UMAX=768
TOKENS=310
def indices(lengths,width):
 lengths=np.asarray(lengths,dtype=np.int32)
 assert lengths.ndim==1 and len(lengths) and min(lengths)>=1 and max(lengths)<=width<=UMAX
 i=np.arange(width+TOKENS)
 keep=(i[None,:]<lengths[:,None])|(i[None,:]>=width)
 ids=np.flatnonzero(keep).astype(np.int32)
 cuq=np.arange(len(lengths)+1,dtype=np.int32)*TOKENS
 cuk=np.cumsum(np.r_[0,lengths+TOKENS],dtype=np.int32)
 return ids,cuq,cuk
def packed(lengths,device,width):
 return tuple(torch.from_numpy(x).to(device,non_blocking=True) for x in indices(lengths,width))
