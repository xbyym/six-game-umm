"""Original miniature freight sets. MuJoCo renders opaque meshes with perspective and depth testing."""
import os,math
from functools import lru_cache
import mujoco as mj
import cv2,numpy as np
from world import D,F,on,R
from stages3d import *
cv2.setNumThreads(1)
WHITE='f8f4dc';METAL='526775';INK='172535';GOLD='ffc239';WOOD='ae6740';TEAK='79432d';PALE='f2b773';BLUE='269bf6';PURP='bb59ee';GREEN='5de69d'
I=np.eye(3).flatten()
def spec(v):return ' '.join(map(str,v))
@lru_cache(None)
def color(s):
 return np.array([int(s[i:i+2],16)/255 for i in (0,2,4)]+[1.],dtype='f')
def zrot(x):
 c=math.cos(x);s=math.sin(x)
 return np.array([c,-s,0,s,c,0,0,0,1])
def xrot(x):
 c=math.cos(x);s=math.sin(x)
 return np.array([1,0,0,0,c,-s,0,s,c])
def yrot(x):
 c=math.cos(x);s=math.sin(x)
 return np.array([c,0,s,0,1,0,-s,0,c])
def normal(a,b):
 x,y,z=b-a;n=math.sqrt(x*x+y*y+z*z)
 if n<=1e-7:return I,0.
 x/=n;y/=n;z/=n
 if abs(z)>.999999:return I,n
 k=1/(1+z)
 return np.array([1-x*x*k,-x*y*k,x,-x*y*k,1-y*y*k,y,-x,-y,z]),n
B=mj.mjtGeom.mjGEOM_BOX;C=mj.mjtGeom.mjGEOM_CYLINDER;S=mj.mjtGeom.mjGEOM_ELLIPSOID;K=mj.mjtGeom.mjGEOM_CAPSULE
class Scene:
 def __init__(self):
  xml=f"""<mujoco>
  <statistic extent="11" center="0 0 .2"/>
  <visual>
  <global offwidth="640" offheight="640"/>
  <quality shadowsize="1536" offsamples="{int(os.getenv('SAMPLES','2'))}" numslices="12" numstacks="8"/>
  <headlight ambient=".45 .45 .47" diffuse=".31 .30 .29" specular=".12 .13 .16"/>
  <map znear=".02" zfar="6" shadowscale="1.0" shadowclip="1.25"/>
  </visual>
  <worldbody>
   <light pos="-4 -2 8" dir=".42 .24 -.9" directional="true" diffuse=".64 .57 .49" specular=".26 .23 .21" castshadow="true"/>
   <light pos="2 4 5" dir="-.2 -.6 -.5" directional="true" diffuse=".19 .25 .34" specular=".08 .09 .12" castshadow="false"/>
   <camera name="set" pos="{spec(EYE)}" xyaxes="{spec(RIGHT)} {spec(TOP)}" fovy="{FOV}"/>
  </worldbody>
  </mujoco>"""
  self.model=mj.MjModel.from_xml_string(xml);self.data=mj.MjData(self.model);mj.mj_forward(self.model,self.data)
  self.r=mj.Renderer(self.model,640,640,max_geom=1800)
  self.r.update_scene(self.data,camera='set');self.sc=self.r.scene;self.geoms=self.sc.geoms
  self.sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
  self.sc.flags[mj.mjtRndFlag.mjRND_FOG]=0
  self.sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
  self.n=0;self.id=None
 def geo(self,ty,p,d,c,mat=I,spec=.13,light=0.):
  g=self.geoms[self.n]
  mj.mjv_initGeom(g,ty,np.asarray(d,'d'),np.asarray(p,'d'),mat,color(c))
  g.specular=spec;g.shininess=.45;g.emission=light
  g.category=mj.mjtCatBit.mjCAT_DYNAMIC;g.objid=-1;g.objtype=mj.mjtObj.mjOBJ_UNKNOWN
  self.n+=1
 def box(self,p,s,c,mat=I,**kw):self.geo(B,p,np.array(s)*.5,c,mat,**kw)
 def ell(self,p,s,c,mat=I,**kw):self.geo(S,p,s,c,mat,**kw)
 def cyl(self,p,r,h,c,mat=I,**kw):self.geo(C,p,[r,h/2,0],c,mat,**kw)
 def bar(self,a,b,r,c,rounded=True,**kw):
  a=np.asarray(a,'d');b=np.asarray(b,'d');m,h=normal(a,b)
  self.geo(K if rounded else C,(a+b)*.5,[r,h/2,0],c,m,**kw)
 def post(self,p):
  x,y,z=p
  self.cyl([x,y,z+.19],.093,.88,TEAK)
  self.cyl([x,y,z+.64],.089,.05,'d5985a')
  for k in (.23,.47):self.cyl([x,y,z+k],.109,.065,METAL)
 def crate(self,p,scale=1.,freight=False):
  s=scale
  def piece(x,y,z,a,b,h,c,m=I):self.box(p+np.array([x,y,z])*s,(s*a,s*b,s*h),c,m)
  piece(0,0,.29,.65,.65,.58,'bf763b')
  for i in (-1,1):
   for j in (-1,1):piece(.294*i,.294*j,.306,.068,.068,.615,TEAK)
   piece(.303*i,0,.6,.066,.67,.048,PALE)
   piece(0,.303*i,.6,.67,.066,.048,PALE)
   piece(0,-.329,.295+.225*i,.60,.033,.049,PALE)
  if freight:
   piece(0,0,.317,.137,.70,.635,'148d88')
   piece(0,0,.65,.67,.12,.032,'36c3a0')
   piece(0,-.358,.315,.161,.025,.13,GOLD)
   piece(0,-.375,.31,.045,.012,.074,INK)
  else:
   piece(0,0,.605,.078,.789,.047,PALE,zrot(.7854));piece(0,0,.604,.078,.789,.047,PALE,zrot(-.7854))
   piece(0,-.349,.302,.071,.034,.64,'df9c54',yrot(.9))
 def ground_dock(self,l):
  self.box((0,0,-.56),(25,22,.16),'182734')
  self.box((0,0,-.275),(7.90,6.11,.5),'354c5a')
  for i in range(35):
   p=plane(D,i)
   self.box(p+[0,0,-.062],[1.025,1.113,.117],('92a5a7','859ea2')[(i+i//7*2)%2])
   for u in (-.43,.43):self.cyl(p+[u,-.475,.003],.023,.012,METAL)
  for j in (-1,1):
   self.box((j*3.79,0,-.09),(.19,5.99,.28),'476377')
   self.box((0,j*2.94,-.09),(7.81,.19,.28),'476377')
   for k in range(-7,8):
    self.box((j*3.79,k*.36,.065),(.15,.14,.028),GOLD if k%2 else INK)
    self.box((k*.44,j*2.94,.065),(.2,.146,.025),GOLD if k%2 else INK)
   for y in (-2.7,-1.45,0,1.45,2.7):
    self.cyl((j*3.79,y,.18),.085,.30,INK);self.cyl((j*3.79,y,.34),.064,.047,'c1f8e6',light=.15)
   for y in (-2.2,.7,2.4):
    x=j*4.38
    self.cyl((x,y,-.38),.31,.25,'355269');self.cyl((x,y,-.26),.24,.076,'54728a')
    self.bar((x,y,-.26),(x,y+1.34,-.26),.091,'445f70')
  for i in range(-6,7):
   x=i*.72
   self.box((x,4.1,-.15),(.70,.79,.57),'233b53')
   self.box((x,4.1,.15),(.54,.67,.041),'345366')
   self.box((x,-3.72,-.31),(.7,.38,.21),'2a495c')
   self.box((x,-3.72,-.19),(.36,.074,.032),'3e7781')
  for col in l['walls']:
   p=plane(D,col)
   self.box(p+[0,0,.22],(.92,1.01,.44),'405369')
   self.box(p+[0,0,.47],(.96,1.035,.067),'2e435b')
   for j in range(3):
    for k in (-1,1):
     self.box(p+[k*.213,(j-1)*.3,.515],(.4,.281,.065),('617384','556d81')[(j+k//2)%2])
   for x in (-.28,.28):self.box(p+[x,-.513,.22],(.1,.025,.36),INK)
  p=plane(D,l['gate'])
  for i in (-1,1):
   self.box(p+[.42*i,.32,.55],(.106,.30,1.1),INK)
   self.box(p+[.42*i,.137,.58],(.126,.08,.89),TEAK)
   self.box(p+[.42*i,.137,1.03],(.128,.083,.105),GOLD)
  self.box(p+[0,.31,1.11],(1.06,.34,.144),METAL)
  self.box(p+[0,.119,1.11],(.78,.042,.149),INK)
  for k in [-.2,0,.2]:self.box(p+[k,.31,1.19],(.11,.3,.032),GOLD)
 def river(self,l):
  self.box((0,0,-.42),(21,20,.35),'156578')
  self.box((0,1.82,-.228),(14,4.34,.041),'118294')
  rng=np.random.default_rng(83)
  for i in range(86):
   x,y=rng.uniform(-5.6,5.6),rng.uniform(.22,3.93)
   self.box((x,y,-.195),(rng.uniform(.1,.69),rng.uniform(.014,.052),.012),['51b6bc','3599ad','0e6d89','218891'][i%4],zrot(rng.uniform(-.07,.07)))
  for side in [0,1]:
   y=-2.27 if not side else 5.07;w=4.72 if not side else 2.25
   self.box((0,y,-.234),(15,w,.36),'55392f')
   for i in range(19 if not side else 9):
    yy=y-w/2+(i+.5)*.25
    for k in range(4):
     x=(k-1.5)*3.7+.58*(i%2)
     self.box((x,yy,-.037),(3.68,.239,.068),['b57748','b97b47','aa6b3c','c48752','b2703f'][(k*13+i*3)%5])
     self.cyl((x-1.735,yy,.002),.018,.017,TEAK)
  for j in range(21):
   p=plane(F,j)
   self.cyl(p+[0,0,.006],.042,.018,'f1c789')
   self.cyl(p+[0,0,.018],.023,.012,TEAK)
  for i in range(16):
   x=(i-7.5)*.68
   self.box((x,5.64,.05),(.655,.62,.54),['476572','668389','577984'][i%3])
   self.box((x,5.65,.35),(.662,.66,.083),'9eb7af')
   self.box((x,-4.53,.01),(.657,.22,.23),TEAK)
  for x in range(-5,6):
   self.post((x*1.04,4.06,0))
   if abs(x-l['x']+3)>1:self.post((x*1.04,.04,-.15))
  for x in [-4,4]:
   for k in range(4):
    p=np.array([x,-.5-k*.97,0]);self.crate(p,.85)
    if k==1:self.crate(p+[0,0,.54],.77)
  for y in [-3.47,4.7]:
   for x in (-3,-2,-1,0,1,2,3):
    p=[x*1.08,y,0]
    self.box(p,[.91,.12,.10],TEAK)
    self.box([p[0],y,.061],[.80,.052,.033],PALE)
  x=(l['x']-3)*1.04
  self.box((x,-.29,.012),(.92,.86,.06),'83502d')
  for k in (-1,1):self.box((x+.41*k,-.29,.056),(.068,.86,.03),PALE)
  self.bar((x,-.565,.063),(x,-.11,.063),.038,GOLD)
  for k in (-1,1):self.bar((x,-.11,.064),(x+k*.16,-.28,.064),.04,GOLD)
 def vessel(self,p):
  self.box(p+[0,0,-.137],(1.64,.91,.225),TEAK)
  self.box(p+[0,0,-.029],(1.60,.89,.06),'bd854e')
  for k in [-1,1]:
   self.box(p+[.85*k,0,-.049],(.091,.94,.39),WOOD)
   self.box(p+[.85*k,0,.163],(.11,.98,.065),PALE)
   self.box(p+[0,.44*k,.04],(1.69,.062,.235),TEAK)
   self.box(p+[0,.44*k,.17],(1.76,.077,.041),PALE)
   self.cyl(p+[.72*k,.37,.32],.057,.46,INK)
   self.cyl(p+[.72*k,.37,.53],.073,.075,GOLD,light=.2)
   for x in [-.58,.58]:self.cyl(p+[x,.44*k,.18],.029,.047,GOLD)
  for j in range(-4,5):self.box(p+[j*.168,0,.006],(.155,.76,.022),'d39a59')
  self.box(p+[0,.322,.18],(1.43,.166,.08),'885234')
 def machine(self,l,r,s,z,u):
  for i,(pname,lname) in enumerate([('pad','lever'),('padB','leverB')]):
   if l[lname]<0:continue
   c=PURP if i else BLUE
   q=plane(D,l[pname])
   down=lambda a:float(a[1]>>(2*i)&1)
   pressed=lerp(down(s),down(z),ease((u-.45)/.55))
   self.box(q+[0,0,.022],(.88,.91,.05),INK)
   self.box(q+[0,0,.058],(.81,.84,.056),c)
   self.box(q+[0,0,.105-.029*pressed],(.64,.67,.045),'345463'if pressed<.5 else GREEN)
   for k in (-1,1):self.bar(q+[-.15,k*.11,.14],q+[.15,k*.11,.14],.028,c)
   q=plane(D,l[lname])
   self.cyl(q+[0,0,.115],.309,.23,INK)
   self.cyl(q+[0,0,.24],.32,.065,c)
   self.cyl(q+[0,0,.304],.249,.063,METAL)
   for k in (-1,1):self.box(q+[0,.115*k,.38],(.14,.115,.214),INK)
   down=lambda a:float(a[1]>>(2*i+1)&1)
   state=lerp(down(s),down(z),ease(u*1.45))
   a=(state-.5)*1.27
   tip=q+[.46*math.sin(a),0,.43+.46*math.cos(a)]
   self.bar(q+[0,0,.43],tip,.046,'bec0bf')
   self.ell(tip,(.133,.133,.14),c,spec=.31)
   self.cyl(q+[0,-.187,.42],.061,.055,GOLD,xrot(math.pi/2))
  gate=lerp(on(r,s[1]),on(r,z[1]),ease((u-.32)/.68))
  if getattr(self,'gate_override',None) is not None:gate=self.gate_override
  p=plane(D,l['gate'])
  self.box(p+[0,.087,1.12],(.38,.043,.081),GREEN if gate>.5 else 'ff6545',light=.25)
  self.box(p+[0,.30,1.2],(.34,.21,.049),GREEN if gate>.5 else 'ff6545',light=.2)
  self.box(p+[0,.083,.019],(.70,.44,.043),GREEN if gate>.5 else '963b37')
  height=max(.006,(1-gate)*1.04)
  if height>.01:
   for j in range(6):
    self.box(p+[0,.30,1.04-height*(j+.5)/6],(.74,.135,height/6*.96),'ce653e'if j%2 else 'e28b54')
   self.box(p+[0,.221,1.049-height],(.764,.085,.063),INK)
   self.box(p+[0,.17,1.049-height],(.36,.047,.054),GOLD)
  for n in [2,3]:
   if s[n]<0:continue
   a=plane(D,s[n]);b=plane(D,z[n]);q=lerp(a,b,ease(u))
   lift=lerp(float(s[n] in (l['pad'],l['padB'])),float(z[n] in (l['pad'],l['padB'])),ease(u))
   self.crate(q+[0,0,.102*lift],.96)
 def actor(self,p,person=True,walk=0,arm=0):
  c='155fbd'if person else '317e6e';hat='184386'if person else 'eab455';shade='0b2959'if person else '925730'
  skin='efae7c'if person else 'cd8553'
  for side in (-1,1):
   t=walk*side
   foot=p+[.101*side,.108*t-.036,.091+.051*max(t,0)]
   self.bar(p+[.096*side,0,.342],foot,.078,'294153'if person else '554132')
   self.ell(foot,(.087,.139,.076),'212938')
  self.ell(p+[0,0,.411],(.212,.151,.225),c)
  self.box(p+[0,.14,.444],(.30,.136,.248),'663d2a')
  for side in (-1,1):
   hand=p+[side*(.239+.04*arm),-.075-.077*walk*side,.35+.147*arm+.04*walk*side]
   self.bar(p+[.166*side,0,.512],hand,.066,c)
   self.ell(hand,(.067,.066,.078),skin)
  self.cyl(p+[0,0,.567],.16,.068,'4fe1db'if person else 'ffe1a7')
  self.ell(p+[0,-.076,.749],(.202,.216,.202),skin)
  self.ell(p+[0,-.152,.746],(.184,.146,.173),skin)
  self.ell(p+[0,.048,.797],(.218,.183,.195),'4e3829')
  for i in (-1,1):
   self.ell(p+[.078*i,-.278,.799],(.027,.029,.037),INK)
   self.ell(p+[.078*i-.007,-.3,.817],(.009,.011,.014),WHITE)
  self.ell(p+[0,-.301,.761],(.023,.022,.024),'bc724c')
  if not person:self.ell(p+[0,-.24,.684],(.12,.061,.068),'f0dcc4')
  self.cyl(p+[0,.036,.887],.226 if person else .292,.055,hat,xrot(-.34))
  if person:self.ell(p+[0,-.12,.925],(.184,.089,.034),shade,xrot(-.34))
  self.ell(p+[0,.037,.931],(.229,.223,.134),hat,xrot(-.34))
  self.cyl(p+[0,.036,.924],.225,.054,BLUE if person else shade,xrot(-.34))
  if person:
   self.ell(p+[0,.024,.999],(.191,.181,.089),'237dec')
   self.box(p+[0,-.019,1.087],(.153,.042,.012),'9bfff3')
   self.box(p+[0,.036,1.086],(.042,.148,.013),'9bfff3')
 def key(self,p):
  def pt(x,y):return p+np.array([x*.89-y*.459,x*.459+y*.89,.14*y])
  self.bar(pt(-.035,0),pt(.208,0),.045,'ffd025',light=.26)
  for x in [.117,.192]:self.bar(pt(x,0),pt(x,-.097),.032,GOLD,light=.23)
  for i in range(12):
   a=i*math.pi/6;b=a+math.pi/6
   self.bar(pt(-.116+.105*math.cos(a),.105*math.sin(a)),pt(-.116+.105*math.cos(b),.105*math.sin(b)),.034,'ffda2b',light=.31)
  self.ell(pt(-.18,.088),(.034,.034,.028),WHITE,light=.26)
 def supply(self,name,p):
  if name=='parcel':self.crate(p+[0,0,-.144],.526,True)
  if name=='fuel':
   self.box(p,(.247,.174,.328),'dd3229');self.box(p+[0,0,.192],(.168,.085,.064),'9c211d')
   self.box(p+[0,0,.077],(.263,.181,.063),'ff9d3b')
   self.box(p+[0,0,.235],(.115,.07,.042),INK)
  if name=='ticket':
   self.box(p,(.36,.22,.041),'7118ad',zrot(-.3))
   self.box(p+[0,0,.024],(.309,.183,.032),PURP,zrot(-.3))
   self.cyl(p+[0,0,.047],.043,.013,WHITE)
   self.box(p+[-.103,.027,.051],(.018,.159,.019),WHITE,zrot(-.3))
 def ferry(self,l,s,z,u,player):
  npc=plane(F,l['npc']);self.actor(npc,False)
  self.vessel(boat(l,sail(s,z,u)))
  for i,name in enumerate(['npc','parcel','ticket','fuel']):
   if l[name]<0:continue
   a=bool(s[1]>>i&1);b=bool(z[1]>>i&1)
   pick=lerp(float(a),float(b),ease((u-.35)/.65))
   if i==0:
    dest=keyloc(l,player,l['d'],sail(s,z,u),True)
    start=keyloc(l,npc,l['d'],0,False)
   else:
    start=plane(F,l[name])+[0,0,.19 if name!='ticket' else .065]
    if z[0]==l[name] and not b:start[0]+=.34*(-1 if name=='ticket'else 1)
    dest=player+np.array([[0,0,0],[.383*l['d'],-.112,.51],[-.31,.23,.947],[.32,.22,.959]][i])
   q=lerp(start,dest,pick)+[0,0,.29*math.sin(math.pi*pick)]
   if i==0:self.key(q)
   else:self.supply(name,q)
 def draw(self,l,r,s,z,u):
  g=r['game']
  if self.id is not l:
   self.n=0
   if g==D:self.ground_dock(l)
   else:self.river(l)
   self.base=self.n;self.id=l
  self.n=self.base
  p=hero(g,l,s,z,u)
  moved=s[0]!=z[0]
  self.actor(p,True,math.sin(math.pi*2*u)if moved else 0,math.sin(math.pi*u)if s[1]!=z[1]else 0)
  if g==D:self.machine(l,r,s,z,u)
  else:self.ferry(l,s,z,u,p)
  self.sc.ngeom=self.n
  return self.r.render()
 def close(self):self.r.close()
if __name__=='__main__':
 import json,time
 from pathlib import Path
 d=Path(os.environ['DL']);g=Scene()
 rows=list(map(json.loads,open(Path(os.environ['TMP2'])/'work/val.jsonl')))
 ts=time.time()
 for i,u in enumerate(['val-ferry_npc-B-000200','val-dock-B-000000','val-dock-B-000010','val-ferry_npc-B-000010']):
  rec=next(x for x in rows if x['uid']==u);l=rec['l'];r=R[rec['code']];s,z=rec['states'][:2]
  for j in range(4):a=g.draw(l,r,s,z,0)
  print(i,u,a.shape,g.n,round(time.time()-ts,3),flush=True)
  cv2.imwrite(str(d/f'studio-{i}.png'),cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
 g.close()
