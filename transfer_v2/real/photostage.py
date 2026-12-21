"""State-to-scene bridge. Only the warehouse shutter depends on the rule's value at the current state.
Counterfactual actors have identical gear, pose, illumination and surroundings at action endpoints.
"""
import os,sys,math,time,json,hashlib
from pathlib import Path
from camera import Device,camera
from geometry import v3,base,rz,rx,ry,I,pi
import cv2,numpy as np
from stages3d import plane,boat,hero,keyloc,lerp,sail,ease
from world import D,F,on,R
from functools import lru_cache
ID={1:'player',2:'boatman',3:'key',4:'parcel',5:'ticket',6:'fuel',7:'boat',8:'gate',9:'lever',10:'leverB',11:'pad',12:'padB',13:'crate',14:'crateB',15:'gangway',16:'block',17:'signal',18:'tip A',19:'tip B'}
def style(g,l):
 # Visible permanent structures only. Changing a rule, player, lever, item or cargo position cannot change a style.
 k=(g,l['x'],l['npc'])if g==F else(g,l['gate'],sorted(l['walls']))
 return int(hashlib.sha256(repr(k).encode()).hexdigest()[:4],16)%4
@lru_cache(None)
def cam(g,s,relight):return camera(g==F,s,relight=relight)
class DockStage:
 def __init__(self,dev=0,ss=2,relight=False):
  self.d=Device(dev=dev);self.ss=ss
  self.add=self.d.push
  self.gate_override=None
  self.relight=relight
  self.fixed=None
 def warehouse(self,l,s):
  put=self.add
  put('interior'+str(s%2))
  for i in (-1,1):
   put('racks'+str(int((i>0)^(s>1))),(i*4.424,.108,0),rz(pi if i<0 else 0))
   put('steel_drum',(i*3.96,-2.909,0))
   put('rusty_drum',(i*4.364,-2.994,0))
   if abs(i*3.919-(l['gate']-3)*1.04)>1.02:put('loaded',(i*3.919,3.453,0),rz(-.14*i))
   for x in (1.28,2.16,2.994):
    q=x*i
    if abs(q-(l['gate']-3)*1.04)<1.047:continue
    if x==2.994 and i<0:
     put('red_drum',(q-.184,3.432,0));put('rusty_drum',(q+.21,3.57,0))
    elif x==1.28 and i>0:
     put('carton',(q-.19,3.227,0),rz(-.14));put('steel_drum',(q+.172,3.536,0))
    else:
     put('loaded',(q,3.462,0),rz(.029*i))
     if x==2.16:put('loaded',(q,3.461,.394),rz(.052*i))
   put('steel_drum',(i*4.728,-3.046,0))
  for w in l['walls']:put('barrier',plane(D,w),sem=16)
  put('gateframe',plane(D,l['gate']),sem=8)
  for k in (0,1):
   suff='B'if k else''
   if l['lever'+suff]<0:continue
   put(f'lever{k}',plane(D,l['lever'+suff]),sem=k+9)
   put(f'pad{k}',plane(D,l['pad'+suff]),sem=k+11)
 def pier(self,l,sty):
  put=self.add
  put(f'pier{sty%2}')
  x=(l['x']-3)*1.04
  put('board',(x,-.342,0),sem=15)
  for u in range(-5,6):
   xx=u*1.04
   if abs(xx-x)<.984:continue
   if abs(xx-x)>.96:
    put('post',(xx,.196,0))
    if u%2:put('tire',(xx+.193,.279,-.046))
    if abs(u)>=4:put('cleat',(xx,-.259,0))
   if u%2==0:put('post',(xx,3.733,-.146),sc=.88)
  for u in [-1,1]:
   put('loaded',(u*4.264,-1.196,0),rz(u*.043))
   put('loaded',(u*4.258,-1.198,.394),rz(-u*.017))
   put('rusty_drum',(u*3.993,-2.036,0))
   put('steel_drum',(u*4.23,-2.343,0))
   put('lifering',(u*4.224,-2.36,.536),rz(.24*u),.9)
   put('cleat',(u*3.993,-.43,0))
   put('carton',(u*4.276,-2.815,0),rz(.227*u))
   put('loaded',(u*3.703,5.064,.049),rz(.062*u))
   put('rusty_drum',(u*.985,5.046,.041))
  put('lifering',(-2.203,-3.499,.051),rz(.45),1.02)
 def machine(self,l,r,s,z,u):
  put=self.add
  for i,suffix in enumerate(['','B']):
   if l['lever'+suffix]<0:continue
   bit=lambda a:float(a[1]>>(2*i)&1)
   pressed=lerp(bit(s),bit(z),ease((u-.385)/.615))
   put(f'scale{i}',plane(D,l['pad'+suffix])+[0,0,-.036*pressed],sem=i+11)
   bit=lambda a:float(a[1]>>(2*i+1)&1)
   state=lerp(bit(s),bit(z),ease((u-.113)/.76))
   put(f'handle{i}',plane(D,l['lever'+suffix])+[0,0,.422],ry((state-.5)*1.46),sem=i+18)
  opened=lerp(on(r,s[1]),on(r,z[1]),ease((u-.31)/.69))
  if self.gate_override is not None:opened=self.gate_override
  p=plane(D,l['gate'])
  if opened<.997:put('shutter',p+[0,.419,1.384*opened],I,(1.,1.,1.-opened),8)
  put('beacon'+str(int(opened>=.5)),p,sem=17)
  for n in (2,3):
   if s[n]<0:continue
   z0=.067 if s[n]in(l['pad'],l['padB'])else 0.
   z1=.067 if z[n]in(l['pad'],l['padB'])else 0.
   q=lerp(plane(D,s[n])+[0,0,z0],plane(D,z[n])+[0,0,z1],ease(u))
   put('crate',q,sem=n+11)
 def ferry(self,l,s,z,u,player,reach):
  put=self.add
  npc=plane(F,l['npc'])
  picks_key=((s[1]^z[1])&1) and reach
  turn=I
  if picks_key:
   direction=plane(F,s[0])-npc;direction/=np.linalg.norm(direction)
   npc=npc+direction*(.078*sin_pi(u))
   turn=rz(direction[0]*.143*sin_pi(u))
  put('sailor'+str(l['d'])+'_'+(reach if picks_key else'rest'),npc,turn,sem=2)
  motion=sail(s,z,u)
  put('skiff',boat(l,motion),rx(math.sin(pi*motion)*.038),sem=7)
  d=l['d']
  for k,name in enumerate(['npc','parcel','ticket','fuel']):
   if l[name]<0:continue
   a,b=bool(s[1]>>k&1),bool(z[1]>>k&1)
   t=lerp(float(a),float(b),ease((u-.087)/.841))
   if name=='npc':
    st=keyloc(l,npc,d,0.,False)
    en=keyloc(l,player,d,motion,True)
    # A slight diagonal makes the ring and bow visible at the standard camera height.
    yaw=.66*d+(.0 if d==1 else pi)
    m=rz(yaw+t*(pi-1.32)*d)@rx(.22)
    if picks_key:
     # Meet between both gloved hands. Pass by way of the midpoint at shoulder height.
     mid=(npc+player)*.5+[0,-.078,.741]
     n0=2*t if t<=.5 else 2*(t-.5)
     p=lerp(st,mid,n0)if t<=.5 else lerp(mid,en,n0)
     p+=v3([0,-.094,.063])*sin_pi(n0)
    else:p=lerp(st,en,t)
    put('key',p,m,.894,3)
   else:
    # Supplies stand off the walkway center. Walking onto their cell does not collect or move them.
    st=plane(F,l[name])+v3([[0,0,0],[.264,-.238,.121],[-.273,-.229,.017],[.268,-.216,.151]][k])
    en=player+v3([[0,0,0],[.334*d,-.122,.423],[-.213,.155,.808],[.207,.144,.791]][k])
    p=lerp(st,en,t)+[0,0,.219*sin_pi(t)]
    m=[I,rz(-.155+.091*t),rz(-.227+.38*t)@rx(.247*t),rz(.19-.279*t)][k]
    put(name,p,m,1.,3+k)
 def draw(self,l,r,s,z,u):
  if u==1.:s=z
  g=r['game'];d=self.d
  fixed=(g,l)
  if self.fixed!=fixed:
   self.fixed=fixed
   d.reset();self.sty=style(g,l)
   if g==D:self.warehouse(l,self.sty)
   else:self.pier(l,self.sty)
   self.nb=d.i,d.tris
  d.i,d.tris=self.nb
  p=hero(g,l,s,z,u)
  if g==D:
   def feet(a):return .094 if a[0]in(l['pad'],l['padB'])else .035 if a[0]==l['gate']else 0.
  else:
   def feet(a):return .056 if a[0]==l['x']and not a[4]else 0.
  p=p+[0,0,lerp(feet(s),feet(z),ease(u))]
  reach=None;pose='rest';turn=I
  if 0.<u<1.:
   if s[0]!=z[0] and not(g==F and z[4]and u>=.5):
    delta=z[0]-s[0]
    pose={1:'e',-1:'w',7:'s',-7:'n'}[delta]+str(round(4*u))
    if g==D:
     turn=rz(.283*delta*sin_pi(u))if abs(delta)==1 else I
   elif s[1]!=z[1]:
    reach='give'if u!=.5 else'reach';pose=reach
    if g==F:opts=[l[k]for i,k in enumerate(['npc','parcel','ticket','fuel'])if (s[1]^z[1])>>i&1]
    else:opts=[l[k]for i,k in [(1,'lever'),(3,'leverB')]if (s[1]^z[1])>>i&1]
    if opts and opts[0]!=s[0]:
     dr=plane(g,opts[0])-plane(g,s[0]);dr/=np.linalg.norm(dr)
     p+=dr*(.086 if g==F else .148)*sin_pi(u)
     turn=rz((.197 if g==F else .72)*dr[0]*sin_pi(u))
  self.add('worker'+(''if g==D else str(-l['d']))+'_'+pose,p,turn,sem=1)
  if g==D:self.machine(l,r,s,z,u)
  else:self.ferry(l,s,z,u,p,reach)
  return d.capture(cam(g,self.sty,self.relight),self.ss)
def sin_pi(u):
 return 0. if u<=0. or u>=1. else math.sin(math.pi*u)
def pretest():
 out=base/'tests';out.mkdir(exist_ok=True)
 rows=list(map(json.loads,open(Path(os.environ['TMP2'])/'three/work/train.jsonl')))
 sc=DockStage()
 for g in (D,F):
  for j in range(4):
   r=next(r for r in rows if r['game']==g and not r['simple']and style(g,r['l'])==j and r['s'][1] in (1,2,6,4,11) and (g==D or 'depart'in sum(r['events'],[])))
   print(g,j,r['s'],r['l'],r['events'],flush=True)
   for t in [0,4]:
    a=r['states'][t]
    im=sc.draw(r['l'],R[r['code']],a,a,1.)
    counts=np.bincount(im[:,:,3].ravel(),minlength=20)
    print(t,sc.d.i,sc.d.tris,'visible',counts[1:].tolist())
    cv2.imwrite(str(out/f'{g}-{j}-{t}.png'),im[...,:3])
 n=90
 a=time.time()
 for j in range(n):sc.draw(r['l'],R[r['code']],r['s'],r['s'],1.)
 print('ms per render',round((time.time()-a)*1000/n,3))
if __name__=='__main__':pretest()
