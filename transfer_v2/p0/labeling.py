"""Each position maps a hard event label to a single K/V pair at every layer."""
from commonp import *
import torch
from torch import nn
class EventTable(nn.Module):
 def __init__(self):
  super().__init__()
  self.cells=nn.Parameter(torch.tensor(initialize_codes(),dtype=torch.bfloat16))
  self.register_buffer('selector',torch.tensor(table(),dtype=torch.bfloat16),persistent=False)
  self.register_buffer('offset',torch.tensor([[0,len(codes)]],dtype=torch.long),persistent=False)
  self._checked=False
  self.cells.register_hook(self.confirm)
 def confirm(self,grad):
  if not self._checked:
   assert torch.isfinite(grad).all()and (grad!=0).any()
   if int(os.getenv('LOCAL_RANK','0'))==0:print('Verified nonzero event table gradient',float(grad.float().norm()),flush=True)
   self._checked=True
  return grad
 def forward(self,x):
  assert x.dtype==torch.long and x.ndim==2 and x.shape[1]==2 and not x.requires_grad
  v=self.selector[(x+self.offset).flatten()]
  activations=v@self.cells.flatten(1)
  return activations.view(len(x),2,36,2,2,128).permute(0,2,3,1,4,5).contiguous()
