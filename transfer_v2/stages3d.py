"""Camera and motion for a real 3D MJCF scene. Units are metres and seconds."""
import math
import numpy as np
from world import D,F
EYE=np.array([1.20,-8.65,10.8]);LOOK=np.array([0.,-.12,.08])
UP=np.array([0.,0.,1.]);FOV=37.
def unit(x):return x/np.linalg.norm(x)
FORWARD=unit(LOOK-EYE);RIGHT=unit(np.cross(FORWARD,UP));TOP=unit(np.cross(RIGHT,FORWARD))
M=np.stack([RIGHT,-TOP,FORWARD])
def proj(p):
 t=M@(np.asarray(p)-EYE)
 return 320+t[:2]/t[2]*(320/math.tan(math.radians(FOV/2)))
def plane(g,p):
 x=(p%7-3)*1.04
 return np.array([x,(2-p//7)*1.13 if g==D else -.36-(p//7)*1.12,0.])
def ease(x):
 t=min(1,max(0,x));return t*t*(3-2*t)
def lerp(a,b,t):return a+(b-a)*t
def sail(s,z,u):return 1. if s[4]else ease((u-.28)/.72)if z[4]else 0.
def boat(l,t):return np.array([(l['x']-3)*1.04,.62+2.18*t,.045])
def hero(g,l,s,z,u):
 if g==F:
  if s[4]:return boat(l,1)
  if z[4]:
   a=plane(g,s[0]);b=boat(l,sail(s,z,u));t=ease(u/.28)
   return lerp(a,b,t)+[0,0,.19*math.sin(math.pi*t)]
 return lerp(plane(g,s[0]),plane(g,z[0]),ease(u))
def trajectory3d(r):
 s=r['states'];g=r['game'];l=r['l']
 ft=[hero(g,l,s[0],s[0],0.)]+[hero(g,l,a,b,k/4)for a,b in zip(s,s[1:])for k in range(1,5)]
 return [(proj(p)/640.).tolist()for p in ft]
def keyloc(l,p,d,aboard,player):
 return p+np.array([(-1 if player else 1)*d*(.37+.025*aboard),-.13,.61 if player else .67])
def key_coords(r,z):
 l=r['l'];p=hero(F,l,z,z,1)
 return proj(keyloc(l,p,l['d'],z[4],True)),proj(keyloc(l,plane(F,l['npc']),l['d'],0,False))
from functools import lru_cache
@lru_cache(None)
def lattice(g):
 grid=[plane(g,p)for p in range(21 if g==F else 35)]
 if g==F:grid+=[boat({'x':i},1)for i in range(1,6)]
 return np.array(grid),np.stack([proj(p)/2 for p in grid])
def signal(row,foot):
 g=row['game'];grid,xy=lattice(g)
 p=grid[int(np.linalg.norm(xy-foot,axis=1).argmin())].copy()
 points=[]
 for action in row['actions']:
  x,y={'up':(0,1),'down':(0,-1),'left':(-1,0),'right':(1,0)}.get(action,(0,0))
  q=p+[x*1.04,y*(1.13 if g==D else 1.12),0]
  points.append([proj(lerp(p,q,ease(k/4)))/640 for k in range(5)])
  p=q
 return np.array(points,'f')
@lru_cache(None)
def head_indices(g):
 grid,_=lattice(g)
 # Helmet and face area, centered using the fixed camera. A template is derived only from training images.
 pts=np.round(np.stack([proj(p+[0,-.047,.896])for p in grid])/2).astype(int)
 yy,xx=np.meshgrid(np.arange(-6,8),np.arange(-6,7),indexing='ij')
 return (pts[:,1,None]+yy.reshape(1,-1),pts[:,0,None]+xx.reshape(1,-1))
def detect(im,g,bank):
 import cv2
 if im.shape[:2]!=(320,320):im=cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA)
 x=im[head_indices(g)].astype('f')
 t=bank[g].reshape(len(x),-1,3)
 err=np.abs(x-t).mean((1,2))
 return lattice(g)[1][err.argmin()]
