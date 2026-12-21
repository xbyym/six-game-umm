"""Headless RGB and object-ID capture. The ID pass never enters model inputs."""
import os,ctypes as ct,json,math,hashlib
from pathlib import Path
import cv2,numpy as np
from stages3d import EYE,LOOK,RIGHT,FORWARD,TOP,UP,FOV,unit
from geometry import v3,base,I,transform
def camera(river,style=0,custom=None,relight=False):
 eye,look,fov=custom if custom else(EYE,LOOK,FOV)
 f=unit(v3(look)-v3(eye));r=unit(np.cross(f,UP));u=unit(np.cross(r,f))
 # Directional sun plus measured sky radiance. A relight uses the same camera and geometry.
 if river:
  presets=[
   ((-.46,-.68,.81),(3.3,2.99,2.55,.84),(.347,.394,.495,1.05),1,.153,.34),
   ((.64,-.42,.96),(2.85,2.81,2.72,.81),(.399,.445,.51,.96),0,.528,.91),
   ((-.82,.36,1.15),(2.92,2.7,2.38,.86),(.336,.388,.485,.92),2,.277,.53),
   ((.46,.57,.70),(2.65,2.32,2.07,.88),(.37,.393,.426,1.18),1,.74,.2),
   ((.91,-.04,.60),(3.63,2.06,1.09,.94),(.28,.34,.51,.75),2,.338,.66)]
 else:
  presets=[
   ((-.60,-.54,1.42),(2.4,2.16,1.92,.91),(.339,.382,.462,.67),0,.14,0),
   ((.55,-.47,1.17),(2.85,2.6,2.29,.89),(.284,.338,.426,.62),2,.65,0),
   ((-.59,.18,1.05),(2.29,2.02,1.73,.95),(.36,.411,.503,.64),0,.38,0),
   ((.48,-.12,1.2),(2.65,2.48,2.26,.93),(.324,.365,.38,.56),1,.21,0),
   ((.77,-.07,.81),(3.19,1.95,.93,1.04),(.25,.34,.45,.43),2,.19,0)]
 light,power,ambient,sky,rotation,water=presets[style%4]
 if relight:
  # options.z is also the seed for water normals and options.w is its base tint.
  # Keep both and the sensor exposure identical to the reference frame.
  light,shift,ambient,sky=presets[4][:4]
  power=shift[:3]+power[3:]
 d=unit(v3(light));x=unit(np.cross(d,UP));y=unit(np.cross(x,d))
 return np.array([[*eye,.5/math.tan(math.radians(fov)*.5)],[*r,0],[*u,0],[*f,0],[*d,0],[*x,1920/15.8],[*y,0],power,ambient,[float(river),sky,rotation,water]],'f')
def ptr(q):
 assert q.flags.c_contiguous
 return ct.c_void_p(q.ctypes.data)
class Device:
 def __init__(self,folder=None,dev=0):
  folder=folder or base/'compiled'
  self.catalog=json.loads((folder/'catalog.json').read_bytes())
  self.objects=self.catalog['geometry']
  self.l=ct.CDLL(str(base/'raster.so'))
  a,b=ct.c_int,ct.c_void_p
  self.l.initialize.argtypes=(a,b,a,b,a,b,a)
  self.l.texture_level.argtypes=(a,a,a,a,b)
  self.l.draw.argtypes=(b,b,a,a,a,b)
  geo=np.load(folder/'mesh.npy',mmap_mode='r')
  m=np.load(folder/'palette.npy')
  sky=np.load(base/'sky.npy')
  assert geo.shape==(self.catalog['faces'],28)and m.shape==(len(self.catalog['materials']),12)and sky.shape==(3,512,1024,4)
  status=self.l.initialize(dev,ptr(geo),len(geo),ptr(m),len(m),ptr(sky),len(sky))
  if status:raise RuntimeError(('initialize',status))
  cv2.setNumThreads(1)
  for tex in [0,1]:
   src=np.load(base/f'maps-{tex}.npy',mmap_mode='r')
   assert len(src)==len(self.catalog['textures'])
   for level in range(11):
    sz=1024>>level
    if level:
     src=np.stack([cv2.resize(x,(sz,sz),interpolation=cv2.INTER_AREA)for x in src])
    status=self.l.texture_level(tex,sz,level,len(src),ptr(src))
    if status:raise RuntimeError(('maps',tex,sz,status))
  self.buf=np.empty((420,16),'f')
  self.reset()
 def reset(self):self.i=0;self.tris=0
 def push(self,name,p=(0,0,0),R=I,sc=1.,sem=0):
  offset,n=self.objects[name]
  a=self.buf[self.i]
  a[:12]=transform(p,R,sc).ravel()
  a[12:]=[offset,self.tris,n,sem]
  self.tris+=n;self.i+=1
 def capture(self,cam,ss=2):
  out=np.empty((640,640,4),'u1')
  status=self.l.draw(ptr(cam),ptr(self.buf),self.i,self.tris,ss,ptr(out))
  if status:raise RuntimeError(('camera',self.tris,self.i,ss,status))
  return out
def test():
 from crew import crew,Library
 test=base/'test-only'
 lib=Library();crew(lib)
 lib.mat('ground',(1.1,1.1,1.1),'concrete_floor_02',.86,.13,.82)
 ob=lib.mesh();ob.box((0,0,-.7),(16,18,1.4),'ground',tile=3.6);lib.add('floor',ob);lib.save(test)
 device=Device(test)
 device.push('floor')
 device.push('worker_rest',(-.35,0,0),sem=1);device.push('sailor_give',(.35,0,0),sem=2)
 for j,pos in enumerate([None,([.23,-3.,1.4],[0,0,.5],29),([.21,-1.8,2.84],[0,0,.5],27)]):
  m=device.capture(camera(False,custom=pos),2)
  print('capture',j,np.bincount(m[...,3].ravel()))
  cv2.imwrite(str(base/f'crew-{j}.jpg'),m[...,:3],[1,98])
if __name__=='__main__':test()
