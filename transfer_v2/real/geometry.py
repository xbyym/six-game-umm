"""Triangle mesh compiler. Flatten a library of static and articulated objects once.
Only scene transforms change per exposure. All measurements are in game units.
"""
from pathlib import Path
import os,math,json
from math import sin,cos,pi,atan2
import numpy as np
from materials import base
I=np.eye(3)
UP=I[2]
def unit(x):
 x=np.asarray(x,dtype='d')
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def rx(a):return np.array([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
def ry(a):return np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
def rz(a):return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]])
def basis(d,axis=None):
 n=unit(d)
 if axis is None:axis=UP if abs(n[2])<.98 else I[1]
 u=unit(np.cross(axis,n))
 return np.stack([u,np.cross(n,u),n],1)
def rotate(a,b):
 u=unit(a);v=unit(b);n=np.cross(u,v)
 k=np.array([[0.,-n[2],n[1]],[n[2],0.,-n[0]],[-n[1],n[0],0.]])
 return I+k+(k@k)/max(1.e-8,1.+np.dot(u,v))
def rgb(val):
 if not isinstance(val,str):return np.asarray(val)
 return (np.array([int(val[k:k+2],16)for k in range(0,6,2)])/255.)**2.2
def diag(sc):
 if np.ndim(sc)==0:return I*sc
 return np.diag(sc)
def transform(p,rot,sc):
 m=np.empty((3,4),'f');m[:,:3]=rot*sc;m[:,3]=p
 return m
def v3(a):return np.asarray(a,dtype=float)
class Library:
 def __init__(self):
  self.items={};self.palette={};self.buffer=[];self.total=0
  self.tex=json.loads((base/'atlas.json').read_bytes())['maps']
 def mat(self,name,color,tex=None,rough=.53,metal=0.,normal=1.,emission=0.):
  assert name not in self.palette,name
  self.palette[name]=[*rgb(color),self.tex.index(tex)if tex else -1,rough,metal,normal,emission,0,0,0,0]
  return name
 def lookup(self,m):
  if isinstance(m,str):
   if m not in self.palette:
    assert len(m)==6,m
    self.mat(m,m)
   return list(self.palette).index(m)
  return m
 def add(self,name,obj):
  assert name not in self.items,name
  buf=obj.export() if isinstance(obj,Builder)else obj
  assert np.isfinite(buf).all()and buf.ndim==2 and buf.shape[1]==28 and len(buf),name
  self.buffer.append(np.asarray(buf,dtype='f'))
  self.items[name]=(self.total,len(buf));self.total+=len(buf)
  assert self.total<2**24
 def mesh(self):return Builder(self)
 def save(self,folder):
  folder.mkdir(exist_ok=True,parents=True)
  ff=np.concatenate(self.buffer,0)
  np.save(folder/'mesh.npy',ff)
  np.save(folder/'palette.npy',np.array(list(self.palette.values()),'f'))
  (folder/'catalog.json').write_text(json.dumps(dict(geometry=self.items,materials=list(self.palette),faces=len(ff),textures=self.tex),indent=1))
  print('Library',len(self.buffer),'objects',len(ff),'triangles',len(self.palette),'materials',flush=True)
class Builder:
 def __init__(self,lib):self.lib=lib;self.parts=[];self.id=0;self.flag=0
 def export(self):return np.concatenate(self.parts,axis=0)
 def triangles(self,p,m,n=None,uv=None,sem=None,flags=None):
  p=v3(p).reshape(-1,3,3)
  if n is None:n=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))[:,None,:]
  out=np.zeros((len(p),28),'f');v=out[:,:24].reshape(-1,3,8)
  v[:,:,:3]=p;v[:,:,3:6]=n
  if uv is not None:v[:,:,6:8]=uv
  out[:,24]=self.lib.lookup(m);out[:,25]=self.id if sem is None else sem;out[:,27]=self.flag if flags is None else flags
  self.parts.append(out)
 def indexed(self,p,faces,m,uv=None,norm=None,smooth=True):
  p=v3(p);faces=np.asarray(faces)
  if norm is None and smooth:
   tri=p[faces];norm=np.zeros_like(p)
   nf=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
   for i in range(3):np.add.at(norm,faces[:,i],nf)
   norm=unit(norm)
  self.triangles(p[faces],m,norm[faces]if norm is not None else None,uv)
 def grid(self,points,norm,uv,m):
  w=points.shape[1]
  ix=np.arange(points.size//3).reshape(points.shape[:2])[:-1,:-1].ravel()
  tri=(ix[:,None]+np.array([0,1,1+w,0,1+w,w])).reshape(-1,3)
  self.triangles(points.reshape(-1,3)[tri],m,None if norm is None else norm.reshape(-1,3)[tri],uv.reshape(-1,2)[tri])
 def quad(self,a,b,c,d,m,tile=1.,offset=(0,0)):
  s,t=np.linalg.norm(v3(a)-b),np.linalg.norm(v3(a)-d)
  uv=np.asarray([[0,0],[s,0],[s,t],[0,t]])/tile+offset
  f=np.array([[0,1,2],[0,2,3]])
  self.triangles(v3([a,b,c,d])[f],m,None,uv[f])
 def rect(self,mid,du,dv,m,tile=1.,offset=(0,0),sub=.68,angle=0):
  du,dv=v3(du),v3(dv);w=np.linalg.norm(du);h=np.linalg.norm(dv)
  u,v=np.meshgrid(np.linspace(-.5,.5,1+max(1,math.ceil(w/sub))),np.linspace(-.5,.5,1+max(1,math.ceil(h/sub))))
  p=v3(mid)+u[...,None]*du+v[...,None]*dv
  tex=np.stack([u*w,v*h],-1)
  if angle:tex=tex@rz(angle)[:2,:2]
  self.grid(p,None,tex/tile+offset,m)
 def box(self,p,sz,m,R=I,tile=1.,offset=(0,0),angle=0.,sub=.68):
  p=v3(p);sz=v3(sz);a=R*sz
  for i in range(3):
   for s in (1,-1):
    self.rect(p+a[:,i]*(s*.5),a[:,(i+1)%3]*s,a[:,(i+2)%3],m,tile,offset,sub,angle)
 def beam(self,a,b,w,h,m,axis=None,tile=1.):
  a=v3(a);b=v3(b)
  self.box((a+b)*.5,(w,h,np.linalg.norm(b-a)),m,basis(b-a,axis),tile)
 def tube(self,a,b,r,m,steps=12,tile=1.,caps=True,r2=None):
  a=v3(a);b=v3(b);h=np.linalg.norm(b-a)
  assert h>1e-7
  R=basis(b-a);r2=r if r2 is None else r2
  theta,t=np.meshgrid(np.linspace(0,2*pi,steps+1),np.linspace(0.,1.,max(2,math.ceil(h/.76)+1)))
  ray=np.stack([np.cos(theta),np.sin(theta),np.zeros_like(theta)],-1)
  rad=r*(1.-t)+r2*t
  p=a+(ray*rad[...,None])@R.T+t[...,None]*(b-a)
  n=unit((ray+[0,0,(r-r2)/h])@R.T)
  uv=np.stack([theta*r,t*h],-1)/tile
  self.grid(p,n,uv,m)
  if caps:
   for i,v in [(-1,b),(0,a)]:
    z=p[i];q=np.stack([np.tile(v,(steps,1)),z[:-1],z[1:]],1)
    self.triangles(q,m,None,((q-v)@R)[:,:,:2]/tile)
 def cyl(self,p,r,h,m,R=I,steps=16,tile=1.,caps=True,r2=None):
  a=R[:,2]*(h/2);self.tube(v3(p)-a,v3(p)+a,r,m,steps,tile,caps,r2)
 def ell(self,p,s,m,R=I,steps=12,rings=7,theta=(-pi/2,pi/2),tile=1.):
  u,v=np.meshgrid(np.linspace(0.,2*pi,steps+1),np.linspace(*theta,rings+1))
  ray=np.stack([np.cos(v)*np.cos(u),np.cos(v)*np.sin(u),np.sin(v)],-1)
  xyz=v3(p)+(ray*s)@R.T
  n=unit((ray/s)@R.T)
  self.grid(xyz,n,np.stack([u,v],-1)*np.mean(s)/tile,m)
 def ring(self,p,r,a,m,R=I,steps=24,res=9,theta=(0.,2*pi),tile=1.):
  u,v=np.meshgrid(np.linspace(*theta,steps+1),np.linspace(0,2*pi,res+1))
  ray=np.stack([np.cos(u),np.sin(u),np.zeros_like(u)],-1)
  n=np.cos(v)[...,None]*ray+np.sin(v)[...,None]*UP
  self.grid(v3(p)+(ray*r+n*a)@R.T,n@R.T,np.stack([u*r,v*a],-1)/tile,m)
 def curve(self,points,r,m,n=8,tile=1.):
  p=v3(points)
  tang=unit(np.gradient(p,axis=0));u=basis(tang[0])[:,0];T=[]
  for t in tang:
   u=unit(u-t*np.dot(t,u));T.append([u,np.cross(t,u)])
  a=np.linspace(0,2*pi,n+1)
  normal=np.stack([np.cos(a),np.sin(a)],1)@v3(T)
  q=p[:,None]+r*normal
  uv=np.stack(np.meshgrid(a*r,np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]),-1)
  self.grid(q,normal,uv/tile,m)
 def include(self,obj,p=(0,0,0),R=I,sc=1.,mat=None):
  b=obj.export().copy()
  v=b[:,:24].reshape(-1,3,8)
  v[...,:3]=(v[...,:3]*sc)@R.T+v3(p);v[...,3:6]=unit((v[...,3:6]/sc)@R.T)
  if mat is not None:b[:,24]=self.lib.lookup(mat)
  if self.id:b[:,25]=self.id
  if self.flag:b[:,27]=self.flag
  self.parts.append(b)
