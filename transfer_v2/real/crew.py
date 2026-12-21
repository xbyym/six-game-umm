"""Clothed adult dock workers. Joint locations come from the CC0 MakeHuman system topology.
The renderer only receives a fitted work suit and arm guards, work boots, head, gloves, and safety gear.
"""
from geometry import *
from functools import lru_cache
from collections import defaultdict
D=base/'crew'
@lru_cache(None)
def read(obj):
 points=[];coords=[];groups=defaultdict(list);g='misc'
 for ln in open(obj):
  if not ln.strip():continue
  t,*a=ln.split()
  if t=='g':g=a[0]
  if t=='v':points.append(list(map(float,a[:3])))
  if t=='vt':coords.append(list(map(float,a[:2])))
  if t=='f':
   ids=[[int(k)-1 if k else 0 for k in x.split('/')[:2]]for x in a]
   for j in range(1,len(ids)-1):groups[g].append([ids[0],ids[j],ids[j+1]])
 return np.array(points),np.array(coords),{k:np.array(v)for k,v in groups.items()}
pts,uv0,fs=read(D/'base.obj')
def stage(p):
 q=p[...,[0,2,1]]*np.array([1.,-1.,1.]);q[...,2]+=8.25
 return q/16.7
jt={k[6:]:stage(pts[np.unique(g[:,:,0])].mean(0))for k,g in fs.items()if k.startswith('joint-')}
def blend(x):x=np.clip(x,0,1);return x*x*(3.-2.*x)
@lru_cache(None)
def fitted(asset):
 kind='eyes'if asset=='low-poly'else'clothes'
 src=D/kind/asset/asset
 orig,uv,l=read(src.with_suffix('.obj'))
 scales=np.zeros(3);mapping=[];start=False
 for ln in open(src.with_suffix('.mhclo')):
  x=ln.split()
  if not x or x[0].startswith('#'):continue
  a=x[0]
  if a.endswith('_scale'):
   j='xyz'.index(a[0])
   scales[j]=abs(pts[int(x[1]),j]-pts[int(x[2]),j])/float(x[3])
  elif a=='verts':start=True
  elif start and len(mapping)<len(orig):
   if len(x)==1:mapping.append(pts[int(x[0])])
   else:
    assert len(x)==9 and scales.min()>0,(asset,x)
    p=pts[list(map(int,x[:3]))]
    mapping.append(np.asarray(x[3:6],float)@p+np.asarray(x[6:],float)*scales)
 tri=np.concatenate(list(l.values()))
 assert len(mapping)==len(orig)
 return stage(np.array(mapping)),tri[:,:,0],uv[tri[:,:,1]]
def two_bones(root,mid,end,target,bend):
 l1,l2=np.linalg.norm(root-mid),np.linalg.norm(end-mid)
 u=unit(target-root);d=np.clip(np.linalg.norm(target-root),abs(l1-l2)+.0001,l1+l2-.0001)
 dist=.5*(d+(l1*l1-l2*l2)/d)
 elbow=root+dist*u+unit(bend-np.dot(bend,u)*u)*math.sqrt(max(0,l1*l1-dist*dist))
 t=root+u*d
 return elbow,t,rotate(mid-root,elbow-root),rotate(end-mid,t-elbow)
def wrist(s,walk,reach,person,keyside):
 # The side of the ready hand comes from the dock layout. Item labels never change body geometry.
 if keyside==s:
  return v3([s*(.266+.042*reach),-.091-.044*reach,(.653 if person else .687)+.037*reach])
 if person and keyside:
  return v3([s*(.244+.052*reach),-.119-.049*reach,.627+.043*reach])
 # Relax the off-duty hand and alternate flexion during the stride.
 swing=0.
 if isinstance(walk,tuple):
  dx,dy,frame=walk
  swing=(.043 if dx else .069)*s*(2-frame)*(dx or dy)
 return v3([s*(.141+.067*reach),-.076-swing-.154*reach,.562+.129*reach+.36*abs(swing)])
def pose(q,walk=0,reach=0,person=True,component='suit',keyside=0):
 q=q.copy()
 x,y,z=q.T
 av=np.abs(x)
 # Skinning weights isolate the sleeves, flex at the elbow and shoulder, and keep the waist continuous.
 foot=component=='boot'
 head=component in ('head','eye')
 palm=component=='glove'
 leg=(1-blend((z-.43)/.13)) if not foot else np.ones_like(x)
 edge=np.interp(z,[.4,.56,.62,.696,.739,.775,.815,.86],[.105,.111,.113,.109,.102,.093,.096,.14])
 arm=blend((av-edge+.014)/.028)*blend((z-.472)/.081)*(1-blend((z-.818)/.024))
 if palm:arm[:]=1
 if head:arm[:]=0
 out=q.copy()
 for s,prefix in [(-1,'r-'),(1,'l-')]:
  same=x*s>=0.
  if not head and not palm:
   a,b,c=[jt[prefix+i]for i in ['upper-leg','knee','ankle']]
   if isinstance(walk,tuple):
    dx,dy,frame=walk
    progress=1 if frame==1 else -1 if frame==3 else 0
    along=s*progress
    height=.057*(int(along>0) if frame==1 else int(along<0) if frame==3 else .44*(s<0))
    if dx:
     stride=(.131 if frame!=2 else .019)*s
     dest=v3([.084*s+stride,-.008-.021*s*progress,.051+height])
    else:
     dest=v3([.071*s,-.011+dy*.156*along,.051+height])
   else:
    stride=s*walk;h=.041*max(0.,stride)
    dest=v3([.081*s,-.005+.129*stride+.018*s,.05+h])
   link,t,upper,lower=two_bones(a,b,c,dest,v3([s*.13,-1.,0]))
   r=(q-a)@upper.T+a
   w=(q-b)@lower.T+link
   lowerweight=blend((b[2]+.048-z)/.096)
   mod=r+(w-r)*lowerweight[:,None]
   toes=(q-c)@rz(.095*s).T+dest
   bootmix=1.-blend((z-.082)/.061)
   if foot:bootmix[:]=1
   mod=mod+(toes-mod)*bootmix[:,None]
   out+=((mod-q)*(same*leg)[:,None])
  if not head and not foot:
   a,b,c=[jt[prefix+i]for i in ['shoulder','elbow','hand']]
   t=wrist(s,walk,reach,person,keyside)
   elbow,hand,upper,lower=two_bones(a,b,c,t,v3([s,-.08,-1.4]))
   p1=(q-a)@upper.T+a
   p2=(q-b)@lower.T+elbow
   w=blend(((av-abs(b[0]))*(.81*s*s)-.52*(z-b[2])-.52*(y-b[1])+.029)/.055)
   mod=p1+(p2-p1)*w[:,None]
   if palm:
    # maintain a relaxed work glove pointing toward the handle
    target=hand+(v3([.041*s,-.025,-.026]) if s==keyside or (person and keyside) else v3([.003*s,-.014-.032*reach,-.056+.041*reach]))
    r=rotate(jt[prefix+'hand-2']-c,target-hand)
    mod=(q-c)@r.T+hand
   out+=(mod-q)*(same*arm)[:,None]
 # Bend at the hips as the worker reaches. At the end of an action the pose returns to rest.
 u=blend((z-.395)/.255)[:,None]
 pivot=v3([0.,0.,.44]);out+=((out-pivot)@rx(.106*reach).T+pivot-out)*u
 return out
def materials(lib):
 lib.mat('denim',(.37,.47,.61),'denim_fabric_04',1.09,.004,.88)
 lib.mat('jersey',(.66,.46,.18),'denim_fabric_04',1.06,.004,.8)
 lib.mat('coverall',(.76,.9,1.17),'male_worksuit01',1.13,.008,.8)
 lib.mat('fisher',(4.2,1.76,.37),'male_worksuit01',1.12,.005,.8)
 lib.mat('workboot',(.72,.81,.78),'shoes01',1.02,.02,.77)
 lib.mat('rubberboot',(1.,1.,1.),'shoes04',1.1,.01,.92)
 lib.mat('leather_glove',(1.7,1.25,.89),'brown_leather',.94,.015,.37)
 lib.mat('head1',(1.,1.,1.),'young_caucasian_male',.86,0.,0.)
 lib.mat('head2',(1.08,.97,.91),'young_african_male',.93,0.,0.)
 lib.mat('hardhat','ff9206',None,.245,.065,.7,.075)
 lib.mat('helmet','f3efe6',None,.31,.02)
 lib.mat('rubber','1d2124',None,.66,.018)
 lib.mat('hi-vis','bfcfca',None,.41,.28,.5,.13)
 lib.mat('webbing','212731',None,.8,0.)
def worker(lib,person,walk,reach,keyside=0):
 ob=lib.mesh()
 def worn(g,name,m):
  q,face,uv=fitted(name)
  ob.indexed(pose(q,walk,reach,person,g,keyside),face,m,uv)
 worn('suit','male_worksuit01','coverall'if person else'fisher')
 worn('boot','shoes01'if person else'shoes04','workboot'if person else'rubberboot')
 worn('eye','low-poly','382e25')
 only=fs['body'];v=stage(pts)
 fs3=v[only[:,:,0]]
 for k,idx,m in [('head',fs3[:,:,2].min(1)>.812,'head1'if person else'head2'),
                 ('glove',(np.abs(fs3[:,:,0]).max(1)>.241)&(fs3[:,:,2].max(1)>.49),'leather_glove')]:
  f=only[idx]
  ids,ix=np.unique(f[:,:,0],return_inverse=True)
  ob.indexed(pose(v[ids],walk,reach,person,k,keyside),ix.reshape(-1,3),m,uv0[f[:,:,1]])
 # The workwear proxy ends at mid upper arm. Protective sleeves run from inside that hem to the gloves.
 sleeves=lib.mesh()
 m='denim' if person else 'jersey'
 for sign,prefix in [(-1,'r-'),(1,'l-')]:
  a,b,c=[jt[prefix+i]for i in ['shoulder','elbow','hand']]
  t=wrist(sign,walk,reach,person,keyside)
  e,h,*_=two_bones(a,b,c,t,v3([sign,-.08,-1.4]))
  sleeves.tube(a+(e-a)*.08,e,.034,m,18,.29,r2=.03)
  sleeves.tube(a+(e-a)*.405,a+(e-a)*.65,.043,m,18,.31,r2=.04)
  sleeves.ell(e,(.031,.033,.031),m,tile=.29)
  sleeves.tube(e,h,.033,m,16,.28,r2=.022)
  for start,stop,c0,r0 in [(.015,.102,m,.033),(.136,.187,'hi-vis',.032),(.197,.246,m,.0322),(.61,.7,m,.0267),(.8,.965,'leather_glove',.0264)]:
   sleeves.tube(e+(h-e)*start,e+(h-e)*stop,r0,c0,20,.17)
  sleeves.ell(h,(.024,.023,.023),'leather_glove')
  sleeves.ell(h+v3([sign*.018,-.011,-.012]),(.028,.021,.018),'leather_glove',ry(.44*sign))
 pivot=v3([0.,0.,.44]);rot=rx(.106*reach)
 ob.include(sleeves,pivot-rot@pivot,rot)
 # Reinforced hardhat rim and center rib; paired reflective bands on the work gear.
 helm=lib.mesh()
 cap='hardhat'if person else'helmet'
 helm.ell((0,-.026,.943),(.077,.103,.073),cap,steps=24,rings=10,theta=(-.12,pi/2))
 helm.ell((0,-.043,.941),(.088,.123,.01),cap,steps=28)
 helm.ell((0,-.033,.942),(.02,.098,.079),cap,steps=18,theta=(0,pi/2))
 for sign in [-1,1]:
  helm.ell((.032*sign,-.026,.946),(.008,.092,.067),cap,steps=12,theta=(0,pi/2))
  helm.ell((.063*sign,.007,.909),(.018,.032,.04),'rubber')
  helm.box((.065*sign,-.002,.909),(.025,.067,.025),cap,rx(.15))
  helm.tube((.072*sign,-.048,.929),(.065*sign,-.071,.896),.004,'rubber')
  helm.ell((.027*sign,-.090,.929),(.032,.01,.017),'rubber',ry(.084*sign))

 helm.tube((-.034,-.098,.928),(.034,-.098,.928),.0035,'webbing')
 # Webbing and high visibility piping.
 for s in [-1,1]:
  x=.073*s
  helm.curve([[x,-.06,.626],[x,-.093,.692],[x,-.09,.76],[x,-.055,.808],[x,.002,.823],[x,.068,.798],[x,.077,.667]],.017,'webbing')
  helm.curve([[x,-.11,.689],[x,-.103,.765],[x,-.054,.819],[x,.002,.837],[x,.07,.812]],.008,'hi-vis')
  helm.box((x,-.105,.723),(.039,.012,.026),'rubber',ry(.02))
  helm.box((x,-.113,.726),(.025,.006,.008),'hi-vis')
 # Pack frame, front grab rail, and side straps. An item attaches only when held.
 if person:
  helm.box((0,.108,.706),(.234,.104,.193),'webbing')
  helm.box((0,.162,.725),(.186,.028,.13),'2d4652')
  for s in [-1,1]:
   helm.tube((.103*s,.145,.633),(.103*s,.145,.827),.012,'rubber')
   helm.tube((.1*s,.142,.755),(.186*s,.142,.755),.014,'webbing')
   helm.tube((.177*s,.141,.721),(.177*s,.141,.789),.011,'rubber')
 t=rx(.106*reach);pivot=v3([0.,0.,.44])
 ob.include(helm,pivot-t@pivot,t)
 return ob
def crew(lib):
 materials(lib)
 for label,person in [('sailor',False),('worker',True)]:
  for side in [0,-1,1]:
   pre=label+('_'if not side else str(side)+'_')
   for pose_name,walk,reach in [('rest',0,0),('give',0,.7),('reach',0,1.)]:
    lib.add(pre+pose_name,worker(lib,person,walk,reach,side))
   if person:
    for code,dx,dy in [('e',1,0),('w',-1,0),('n',0,1),('s',0,-1)]:
     for j in [1,2,3]:
      lib.add(pre+code+str(j),worker(lib,True,(dx,dy,j),.105 if j%2 else .013,side))
if __name__=='__main__':
 lib=Library();crew(lib)
 for n in ('male_worksuit01','shoes01','shoes04','low-poly'):
  v=fitted(n)[0]
  print(n,v.shape,v.min(0),v.max(0))
 print('Clothed posed meshes',lib.total);print(lib.items)
