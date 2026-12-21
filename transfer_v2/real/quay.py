"""Timber and concrete river landings, safety rails, utility boat and moorings."""
from fittings import *
def wheel(o,p,R=I):
 a=o.lib.mesh()
 for rad in [.135,.147,.158]:
  a.ring((0,0,0),rad,.036,'rubber',steps=24,res=10)
 for k in [-1,1]:
  a.ring((0,0,k*.027),.15,.012,'black',steps=24,res=7)
  a.ring((0,0,k*.022),.112,.012,'black',steps=24,res=7)
 o.include(a,p,R)
def lifering(lib):
 a=lib.mesh()
 a.ring((0,0,0),.162,.044,'redpaint',steps=36,res=11,tile=.62)
 for j in range(4):
  z=(j+.5)*pi*.5
  a.ring((0,0,0),.162,.046,'iv',steps=6,res=11,theta=(z-.19,z+.19))
  a.tube((.192*cos(z),.192*sin(z),0),(.218*cos(z),.218*sin(z),0),.013,'iv')
 a.ring((0,0,0),.215,.009,'rope',steps=40,res=6,tile=.17)
 return a
def bollard(o,p,sc=1.):
 a=o.lib.mesh()
 a.box((0,0,.011),(.237,.181,.023),'iron')
 a.cyl((0,0,.112),.058,.211,'iron',steps=16)
 a.cyl((0,0,.214),.083,.041,'metal',steps=16)
 a.cyl((0,0,.231),.067,.018,'iron',steps=16)
 a.cyl((0,0,.133),.021,.251,'metal',ry(pi/2),12)
 for i in [-1,1]:
  for j in [-1,1]:bolt(a,(i*.09,j*.065,.025),.014)
 o.include(a,p,I,sc)
def coil(o,p,r=.136,s=1.):
 q=np.linspace(.0,8*pi,145)
 q0=np.column_stack([(r+.0028*q)*np.cos(q),(.8*r+.0031*q)*np.sin(q),.016+.0056*q])
 o.curve(v3(p)+s*q0,.016*s,'rope',7,.12)
def pole(lib):
 a=lib.mesh()
 a.cyl((0,0,-.15),.129,1.29,'planks',steps=18,tile=.47)
 a.cyl((0,0,.472),.141,.078,'metal',steps=18)
 a.cyl((0,0,.519),.147,.041,'ivory',steps=18,r2=.096)
 a.cyl((0,0,.184),.132,.112,'iron',steps=18)
 for z in [.082,.123,.146]:a.ring((0,0,z),.139,.015,'rope',steps=19,res=6,tile=.17)
 bolt(a,(0,-.135,.214),.03,rx(pi/2))
 return a
def watercraft(lib):
 a=lib.mesh()
 # Full hard chine hull, deck and gunwales. Station footprints narrow toward the bow.
 outline=v3([[-.733,-.477],[-.286,-.5],[.286,-.5],[.733,-.477],[.783,-.12],[.752,.297],[.677,.548],[.46,.808],[.177,.978],[0,1.014],[-.177,.978],[-.46,.808],[-.677,.548],[-.752,.297],[-.783,-.12]])
 def shell(s,z):
  return np.column_stack([outline*s,z+.092*np.maximum(0.,outline[:,1]-.31)])
 layers=[(.67,-.544),(.89,-.267),(.956,-.189),(.97,-.152),(.99,.046),(1.,.098),(1.005,.145),(.938,.146),(.899,-.017)]
 for (s,z),(u,v),m in zip(layers,layers[1:],['rust','marine','redpaint','ivory','teal','rubber','ivory','marine']):
  lo,hi=shell(s,z),shell(u,v)
  for j in range(len(lo)):a.quad(lo[j-1],lo[j],hi[j],hi[j-1],m,tile=1.73,offset=(j*.116,.28))
 top=shell(.917,-.015);bot=shell(.915,-.041)
 for j in range(len(top)):a.triangles([[top[j-1],top[j],[0,0,-.011]]],'deck',uv=v3([[top[j-1,:2],top[j,:2],[0,0]]]))
 # Interior planked sole and foot plate.
 for j in range(-5,6):
  x=j*.118;h=1.017-.254*abs(x)**2
  a.box((x,.099,-.022),(.114,h,.045),'lumber',tile=1.12,offset=(.042*j,.078*j),angle=pi/2)
 for side in [-1,1]:
  a.box((side*.578,.076,.075),(.159,.837,.151),'ivory')
  a.box((side*.578,.076,.154),(.173,.84,.023),'teak',tile=.47)
  a.box((side*.586,.24,.189),(.083,.081,.059),'metal')
  a.box((side*.627,-.419,.111),(.197,.175,.134),'teal')
  a.box((side*.64,-.398,.181),(.191,.162,.052),'ivory')
  a.curve([[side*.624,-.411,.209],[side*.689,-.237,.242],[side*.702,.166,.26],[side*.676,.479,.308],[side*.524,.709,.327],[side*.313,.839,.323],[0,.939,.347]],.018,'chrome',10)
  for x,y,z in [(.689,-.237,.242),(.702,.166,.26),(.676,.479,.308),(.524,.709,.327)]:
   a.tube((side*x,y,.069),(side*x,y,z),.013,'chrome')
  for y in [.051,.324]:
   a.cyl((side*.79,y,.007),.065,.273,'ivory',ry(.09*side),16)
   a.ring((side*.787,y,.125),.064,.01,'marine',steps=15,res=6)
   a.tube((side*.786,y,.128),(side*.713,y,.239),.008,'rope')
 a.box((0,.546,.06),(1.027,.168,.136),'marine')
 a.box((0,.544,.144),(1.201,.193,.056),'lumber',tile=.907)
 a.box((0,.728,.078),(.658,.223,.153),'ivory')
 a.box((0,.59,.261),(.356,.155,.198),'teal')
 a.box((0,.538,.381),(.386,.09,.053),'iv')
 a.ring((0,.444,.283),.103,.014,'rubber',rx(1.21))
 a.cyl((0,.493,.27),.027,.147,'metal',rx(pi/2))
 for j in [-1,1]:
  a.cyl((.113*j,.508,.359),.031,.026,'metal',rx(pi/2))
  a.cyl((.113*j,.492,.359),.023,.012,'black',rx(pi/2))
 a.box((0,.647,.456),(.516,.024,.174),'blueglass',rx(.28))
 a.tube((-.268,.631,.531),(.268,.631,.531),.011,'chrome')
 for j in [-1,1]:a.tube((.258*j,.687,.221),(.258*j,.63,.533),.009,'chrome')
 a.include(lifering(lib),(-.448,.527,.201),I,.76)
 coil(a,(.44,.501,.19),.098,.74)
 # A small offset outboard leaves the stern center free for boarding.
 a.box((.459,-.564,.016),(.212,.129,.337),'iron')
 a.cyl((.46,-.638,-.221),.049,.459,'metal')
 a.ell((.46,-.587,.211),(.131,.155,.146),'graphite',steps=21,rings=12)
 a.box((.46,-.601,.176),(.249,.245,.136),'rubber')
 a.box((.46,-.6,.254),(.25,.244,.038),'redpaint')
 a.box((.46,-.608,.338),(.131,.117,.018),'graphite')
 a.tube((.382,-.616,.134),(.186,-.556,.173),.02,'chrome')
 a.box((0,-.478,.152),(.556,.066,.031),'ivory')
 return a
def mooring(lib,j):
 a=lib.mesh()
 # Opposite pier and service strip.
 a.box((0,5.266,-.426),(15.,2.85,.922),'concrete',tile=1.41)
 a.rect((0,5.278,.036),(14.7,0,0),(0,2.84,0),'road',2.8)
 a.rect((0,4.167,.039),(14.6,0,0),(0,.052,0),'goldpaint',.57)
 a.box((0,3.863,-.044),(14.7,.092,.137),'planks',tile=.84)
 for i in range(-6,7):
  x=i*.96+.236
  a.box((x,4.667,.13),(.119,.114,.24),'teal')
  a.cyl((x,4.666,.388),.026,.488,'metal')
  a.cyl((x,4.666,.646),.043,.058,'ivory')
  a.tube((x,4.663,.303),(x+.962,4.663,.303),.014,'metal')
  a.tube((x,4.663,.603),(x+.962,4.663,.603),.021,'teal')
  if i%3:
   a.box((x+.412,4.615,.417),(.365,.025,.168),'steel')
   hazard(a,(x+.412,4.59,.418),.316,.137,.042,rx(pi/2),'ivory','rust_red')
  a.box((x,3.801,-.064),(.313,.099,.206),'rubber')
  for s in [-1,1]:bolt(a,(x+s*.109,3.747,-.057),.019,rx(pi/2))
  if i%2==0:bollard(a,(x,4.011,.039),.83)
 for i in [-5,-1.68,2.716]:a.include(lifering(lib),(i,4.508,.356),rx(pi/2))
 # Small corrugated maintenance sheds and slatted window frames.
 for i in [-5.13,-1.867,1.4,4.656]:
  a.box((i,6.52,.61),(3.04,1.542,1.26),'wall'if j else'wallblue',tile=1.32)
  a.box((i,6.54,1.327),(3.21,1.726,.184),'zinc',rx(.061),tile=1.31)
  a.box((i,5.702,.507),(.671,.061,1.019),'teal')
  for s in [-1,1]:
   a.box((i+s*.869,5.702,.747),(.663,.084,.519),'ivory')
   a.box((i+s*.869,5.655,.747),(.592,.032,.446),'blueglass')
   a.box((i+s*.869,5.63,.748),(.019,.032,.482),'iv')
   a.box((i+s*.869,5.628,.752),(.61,.032,.02),'iv')
   a.box((i+s*1.488,5.739,.58),(.088,.073,1.169),'metal')
 # Near quay. Staggered planks or poured slabs with separate edge supports.
 a.box((0,-2.462,-.268),(12.88,5.022,.37),'drift'if not j else'concrete',tile=1.71)
 rng=np.random.default_rng(9397+j)
 if not j:
  for i in range(24):
   y=-.049-.209*i
   for k in range(5):
    x=(k-2)*3.04+(i%3-1)*1.01
    a.box((x,y,-.044),(3.035,.202,.087),'wood'if rng.random()>.13 else'planks',tile=2.1,offset=tuple(rng.uniform(-.5,.7,2)))
    for sign in [-1,1]:
     at=(x+1.448*sign,y,.002)
     bolt(a,at,.012,m='iron')
  for k in range(-3,4):
   a.rect((k*1.04,-1.58,.001),(.013,0,0),(0,3.26,0),'iron',.64)
 else:
  a.box((0,-2.461,-.042),(12.76,5.021,.084),'concrete',tile=3.58)
  for x in [-3.61,-1.51,1.538,3.602]:a.rect((x,-1.764,.0011),(.012,0,0),(0,3.61,0),'iron')
  a.rect((0,-2.11,.001),(10.2,0,0),(0,.012,0),'iron')
  for s in [-1,1]:a.rect((s*3.63,-1.512,.002),(.061,0,0),(0,3.09,0),'ivory',.86)
 a.box((0,.033,-.05),(12.064,.088,.134),'planks',tile=1.8)
 a.rect((0,-.043,.017),(12.2,0,0),(0,.033,0),'goldpaint',.68)
 for k in range(-5,6):
  p=k*1.04
  a.box((p,-3.217,.035),(.998,.101,.069),'planks')
  a.box((p,-3.204,.074),(.944,.071,.013),'ivory')
  for row in range(3):
   # Brass survey studs inset in the deck.
   a.cyl((p,-.36-row*1.12,.0019),.032,.004,'bronze',steps=10)
   a.cyl((p,-.36-row*1.12,.0047),.011,.004,'iron',steps=6)
  if k%2==0:
   a.cyl((p,-3.655,.254),.057,.509,'iron',steps=16)
   a.cyl((p,-3.655,.516),.073,.051,'goldpaint',steps=18)
   for h in [.25,.472]:
    a.curve([[p+2.08*z,-3.655,h-.11*sin(z*pi)]for z in np.linspace(0,1,16)],.019,'rope',9,.14)
 for x in [-4.89,4.89]:
  a.box((x,-1.65,.052),(.245,3.41,.106),'planks',tile=.69)
  for i in range(4):
   y=-.257-i*.976
   a.cyl((x,y,.34),.047,.643,'metal')
   a.cyl((x,y,.67),.043,.041,'ivory')
   if i!=3:
    for z in [.399,.64]:a.tube((x,y,z),(x,y-.976,z),.018,'iron')
 return a
def river(lib):
 for j in [0,1]:lib.add(f'pier{j}',mooring(lib,j))
 lib.add('post',pole(lib));lib.add('skiff',watercraft(lib))
 o=lib.mesh()
 o.box((0,0,.011),(.879,.759,.023),'teal')
 for j in range(8):o.box((0,-.333+j*.093,.029),(.82,.089,.019),'drift',tile=.56,offset=(.28,j*.169))
 for s in [-1,1]:
  o.box((s*.397,0,.039),(.052,.735,.027),'ivory',tile=.51)
  for y in [-.303,.302]:bolt(o,(s*.398,y,.0555),.013)
  o.beam((s*.197,.065,.047),(0,.287,.047),.061,.012,'goldpaint',axis=UP,tile=.47)
 o.box((0,-.031,.045),(.074,.571,.018),'goldpaint')
 lib.add('board',o)
 o=lib.mesh();bollard(o,(0,0,0));coil(o,(.182,-.117,.006),.11,.7)
 lib.add('cleat',o)
 o=lib.mesh();wheel(o,(0,0,0),rx(pi/2))
 o.curve([[-.12,0,.143],[0,-.081,.292],[.12,0,.143]],.016,'rope',7,.16)
 lib.add('tire',o)
 o=lib.mesh();o.include(lifering(lib),(0,0,.011));lib.add('lifering',o)
if __name__=='__main__':
 from crew import materials
 lib=Library();materials(lib);props(lib);river(lib);print('wharf',lib.total)
