"""Pin the forward RMSNorm reductions during target-domain inference only.
Training keeps its own autotuned choices. No change to weights, inputs, noise or numerical dtype.
"""
import os
import torch
from flash_attn.ops.triton.layer_norm import rms_norm_fn, _layer_norm_fwd_1pass_kernel as kernel
class Uniform:
 def __init__(self,source):
  assert (os.getenv('REAL_STAGE')=='1'or os.getenv('INVENTORY_PROBE')=='1') and not torch.is_grad_enabled()
  self.policy={128:1,2048:4}
  if source=='umm':self.policy[1280]=4
  for n in self.policy:
   x=torch.ones((64,n),device='cuda',dtype=torch.bfloat16)
   rms_norm_fn(x,x[0],None,eps=1.e-6)
  self.prior=kernel.cache.copy()
  cfg={c.num_warps:c for c in kernel.configs}
  for k in self.prior:
   kernel.cache[k]=cfg[self.policy[int(k[0])]]
  self.verify()
 def verify(self):
  assert kernel.cache and {int(k[0])for k in kernel.cache}==set(self.policy)
  assert all(v.num_warps==self.policy[int(k[0])]for k,v in kernel.cache.items())
  return dict(rms_forward_warps=self.policy)
 def restore(self):
  self.verify()
  kernel.cache.clear()
  kernel.cache.update(self.prior)
