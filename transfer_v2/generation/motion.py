"""Encode given waypoints as spatial features of the video grid."""
from route import segment
import torch
def encode_route(points,coords):
 # Spatially localized path signal at each of the 100 query locations.
 p=points[:,:,None]*10
 d=coords.float()+.5-p
 g=(-1.5*d.square().sum(-1,keepdim=True)).exp()
 return torch.cat((g,d*g,d.tanh()),-1).flatten(-2).bfloat16()
