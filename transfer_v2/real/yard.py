"""Loading bay geometry. Rear wall bays and drum racks are separate instanced assemblies."""
from fittings import *
def overhead(o):
 # A roof truss grid casts actual shadows but is above the viewing cut.
 o.flag=1
 for i in [-1,1]:
  for j in [-3,0,3]:o.box((i*3.4,j,3.65),(.17,6.8,.129),'metal')
 for j in [-3.9,.9,4.31]:o.box((0,j,3.58),(15.,.114,.1),'iron')
 o.flag=0
def floor(lib,j):
 o=lib.mesh();floor='floor2'if j%2 else 'floor'
 o.box((0,0,-.303),(16,17,.57),'road',tile=3.)
 # Poured slabs. Every contraction joint lies on a cell boundary but no grid overlay is used.
 mat='floor'if j==0 else'floor2'
 o.rect((0,0,0),(12.9,0,0),(0,13.3,0),mat,(4.91,4.48),offset=(.29*j,.117*j),angle=pi/2 if j%2 else .0)
 for k in [-3.5,-.5,2.5]:
  o.rect((k*1.04,0,.0009),(.015,0,0),(0,8,0),'iron',.84)
 for k in [-2.5,.5,2.5]:o.rect((0,k*1.13,.001),(10.5,0,0),(0,.016,0),'iron',.89)
 for s in [-1,1]:
  o.rect((s*3.62,0,.002),(.055,0,0),(0,5.74,0),'goldpaint',.81)
  o.rect((s*3.75,0,.003),(.025,0,0),(0,5.74,0),'ivory',.72)
  for k in range(7):o.rect((s*3.512,-2.5+k*.822,.003),(.124,0,0),(0,.019,0),'ivory')
  o.rect((0,s*2.827,.002),(7.23,0,0),(0,.055,0),'goldpaint',.97)
  # Painted corner marks used as loading guides.
  for k in range(6):
   x=(k-2.5)*1.04
   for y in [-1.695,-.565,.565,1.695]:
    o.rect((x+s*.052,y,.003),(.1,0,0),(0,.015,0),'ivory',.55)
    o.rect((x,y+s*.052,.003),(.015,0,0),(0,.1,0),'ivory',.55)
 # Six drain segments and their hold-downs.
 for j0 in range(8):
  x=(j0-3.5)*1.035
  o.box((x,-3.012,.006),(1.026,.168,.008),'iron',tile=.98)
  for i in range(-7,8):o.box((x+i*.066,-3.012,.009),(.032,.12,.004),'black')
  for s in [-1,1]:bolt(o,(x+s*.461,-3.01,.012),.011)
 # Concrete wall with corrugated cladding, windows and ventilation.
 o.box((0,4.761,1.589),(14,.35,3.18),'block',tile=1.38)
 o.box((0,4.52,.28),(14,.14,.56),'concrete',tile=1.24)
 o.rect((0,4.42,1.756),(13,0,0),(0,0,2.349),'wallblue'if j else'wall',1.74,angle=pi/2)
 for k in np.arange(-6.,6.1,1.55):
  o.box((k,4.387,1.424),(.098,.178,2.83),'iron')
  o.box((k+.75,4.361,1.851),(1.276,.042,.81),'iron')
  for dx in [-.416,0,.416]:
   for dy in [-.196,.196]:
    o.box((k+.751+dx,4.334,1.848+dy),(.392,.032,.371),'blueglass')
  o.box((k+.75,4.29,1.417),(1.316,.173,.069),'metal')
  for z in [.181,1.182,2.731]:bolt(o,(k,4.297,z),.022,rx(pi/2))
 for i,z in enumerate([.71,.90,1.053,2.53]):
  o.tube((-6.1,4.048,z),(6.1,4.048,z),.068 if i==0 else .05,['redpaint','rust','alu','iron'][i],14,.86)
  for x in np.arange(-5,6,1.47):
   o.cyl((x,4.048,z),.075,.058,'metal',ry(pi/2))
   o.box((x,4.224,z),(.045,.306,.078),'iron')
 for s in [-1,1]:
  x=s*3.14
  o.box((x,4.17,1.015),(.211,.164,2.03),'goldpaint')
  o.cyl((x,3.93,.473),.113,.798,'redpaint')
  o.cyl((x,3.93,.78),.114,.092,'ivory')
  o.cyl((x,3.93,.931),.031,.127,'chrome')
  o.box((x,3.93,.972),(.177,.032,.033),'rubber')
  o.curve([[x+.057,3.92,.942],[x+.169,3.91,.893],[x+.206,3.94,.793],[x+.16,3.938,.601]],.018,'rubber')
 for i in range(-6,7):
  if i%2:continue
  o.box((i,4.164,2.692),(.958,.227,.071),'metal')
  o.box((i,4.008,2.694),(.823,.077,.061),'lamp')
  o.cyl((i,4.256,2.603),.024,.383,'metal',rx(pi/2))
 for s in [-1,1]:
  # Indoor columns, power cable, pipe bridges.
  for y in (-3.366,-.09,3.193):
   x=s*4.945
   o.box((x,y,1.69),(.218,.208,3.38),'iron')
   o.box((x,y,.423),(.306,.304,.846),'goldpaint')
   for z in (.191,.496,.781):o.box((x,y,z),(.317,.314,.086),'rubber')
  for k in range(3):
   x=s*(5.061+.17*k)
   o.tube((x,-4.6,.178),(x,4.37,.178),.072,'iron'if k!=1 else'rust',14)
 # Part of the threshold sits under the camera in the foreground.
 o.box((0,-3.952,.109),(14,.321,.218),'concrete',tile=.93)
 hazard(o,(0,-3.953,.221),12.6,.185,.139)
 for i in [-4.41,-3.51,-2.78,2.78,3.51,4.41]:
  o.box((i,-3.85,.331),(.139,.127,.662),'goldpaint')
  o.box((i,-3.85,.472),(.14,.13,.153),'rubber')
  o.cyl((i,-3.85,.69),.069,.059,'alu')
 for x in [-3.5,3.5]:o.tube((x-.871,-3.854,.649),(x+.881,-3.854,.649),.041,'goldpaint')
 # Shadow spill from the sides of a partially covered bay.
 overhead(o)
 return o
def carton(lib):
 v=lib.mesh()
 v.box((0,0,.159),(.431,.343,.318),'birch',tile=1.06,offset=(.114,.67))
 v.box((0,0,.16),(.057,.348,.322),'tape')
 v.box((0,0,.161),(.436,.017,.323),'tape')
 label(v,(.105,-.075,.322),.104,.068)
 label(v,(-.089,-.174,.218),.123,.092,rx(pi/2))
 return v
def racks(lib,variant):
 o=lib.mesh();c=carton(lib);drum=barrel(lib,'blueiron'if variant else'redpaint')
 # The rack extends parallel to the sideline.
 for k in range(4):
  y=(k-1.5)*1.79
  for s in [-1,1]:
   x=s*.402
   o.box((x,y,.929),(.053,.066,1.852),'bluepaint')
   o.box((x,y,.112),(.117,.13,.224),'goldpaint')
   for z in [.419,.726,1.024,1.378,1.701]:
    o.box((x+.023*s,y,z),(.022,.037,.052),'iron')
  for z in [.292,.885,1.48]:
   o.beam((-.404,y,z-.29),(.404,y,z+.29),.035,.048,'iron')
 for z in [.12,.937,1.707]:
  o.box((0,0,z),(.8,5.384,.055),'planks',tile=1.2)
  for x in [-.391,.391]:o.box((x,0,z),(.068,5.407,.095),'redpaint',tile=.92)
  for y in [-2.593,-1.251,-.13,.621,1.41,2.594]:o.box((0,y,z-.085),(.791,.047,.081),'metal')
 rng=np.random.default_rng(273+variant)
 for level,z in enumerate([.148,.969,1.738]):
  for i in range(3):
   for ix in [-1,1]:
    for k in range(3):
     if rng.random()<.25:continue
     p=(.183*ix,(i-1)*1.79+(k-1)*.53,z)
     if i==variant and ix<0:o.include(drum,p)
     else:
      o.include(c,p,rz(pi/2+rng.uniform(-.03,.03)),.94)
      if rng.random()<.57:o.include(c,v3(p)+[0,0,.307],rz(pi/2+rng.uniform(-.04,.04)),.91)
 return o
def pallet(lib):
 o=lib.mesh();c=carton(lib)
 for x in [-.291,0,.291]:o.box((x,0,.033),(.067,.627,.063),'planks')
 for j in range(5):o.box((0,.129*(j-2),.078),(.792,.117,.03),'pale')
 for j in [-1,1]:
  for i in [-1,1]:o.include(c,(.196*i,.153*j,.095),rz(.003*i),.876)
 for s in [-1,1]:o.box((s*.217,0,.221),(.034,.64,.332),'teal')
 return o
def warehouse(lib):
 # Every object is defined in continuous coordinates independently of the labels.
 for k in [0,1]:
  lib.add(f'interior{k}',floor(lib,k));lib.add(f'racks{k}',racks(lib,k))
 lib.add('loaded',pallet(lib));lib.add('carton',carton(lib))
if __name__=='__main__':
 from crew import materials
 lib=Library();materials(lib);props(lib);warehouse(lib);print('bay',lib.total)
