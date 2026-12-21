"""Pure input transform. No target frames, labels, probabilities or learned coordinates."""
import numpy as np,os
from points import grid
def segment(row,foot):
 if os.getenv('WORLD3D')=='1':
  from stages3d import signal
  return signal(row,foot)
 start=np.array(foot,dtype='f')
 points=[]
 scale=np.array(grid(row['game'])[1],'f')
 for act in row['actions']:
  uv={'left':[-1,0],'right':[1,0],'up':[0,-1],'down':[0,1]}.get(act,[0,0])
  u=np.linspace(0,1,5,dtype='f')[:,None]
  if row['game']!='iris_dual':u=u*u*(3-2*u)
  plan=start+u*np.asarray(uv,'f')*scale
  points.append(plan/320)
  start=plan[-1]
 return np.stack(points)
