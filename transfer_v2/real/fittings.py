"""Painted metal, wood, apparel-sized props and industrial fixtures."""
from geometry import *
def palette(lib):
 for name,texture,color,rough,metal,normal in [
 ('floor','concrete_floor_damaged_01',(1.5,1.74,2.03),.98,.03,.61),
 ('floor2','concrete_floor_02',(.73,.81,.94),.89,.01,.74),
 ('concrete','chipped_concrete',(.91,.96,1.05),1.,.02,.69),
 ('block','concrete_block_wall',(1.78,1.7,1.56),1.,.03,.61),
 ('aggregate','gravel',(1.1,1.27,1.41),1.,.02,.92),
 ('road','asphalt_03',(.69,.78,.95),.98,.041,.56),
 ('zinc','corrugated_iron',(.77,.78,.8),.76,.48,.73),
 ('wall','worn_corrugated_iron',(.79,.82,.85),.92,.24,.75),
 ('wallblue','worn_corrugated_iron',(.26,.53,1.07),.74,.25,.75),
 ('panel','painted_metal_shutter',(.88,1.1,1.28),.86,.45,.87),
 ('orangedoor','painted_metal_shutter',(2.37,.56,.14),.84,.31,.65),
 ('blueiron','blue_metal_plate',(1.43,1.26,1.15),.82,.5,.86),
 ('rust','rusty_metal_02',(.48,.41,.35),.89,.34,.76),
 ('wood','old_planks_02',(1.07,1.22,1.31),.89,.025,.87),
 ('lumber','brown_planks_08',(1.,1.08,1.1),.85,.008,.82),
 ('drift','dark_planks',(.84,.85,.86),.86,.05,.86),
 ('planks','rough_wood',(1.35,1.21,1.06),.89,.01,.76),
 ('birch','plywood',(1.21,1.09,.99),1.,.01,.51),
 ('deck','wood_floor_deck',(1.1,2.15,3.8),.73,.017,.51),
 ('teak','wood_table_worn',(1.24,1.49,2.41),.96,.01,.67),
 ('pale','plywood',(1.6,1.54,1.36),.9,.01,.43),
 ('pack','plywood',(1.01,1.56,1.52),1.05,.03,.37),
 ('metal','corrugated_iron',(.41,.43,.46),.61,.72,.07),
 ('iron','blue_metal_plate',(1.1,.75,.58),.89,.46,.56),
 ('goldpaint','rusty_metal_02',(1.43,.96,.046),1.,.07,.09),
 ('ivory','corrugated_iron',(1.23,1.15,.94),1.26,.11,.08),
 ('redpaint','corrugated_iron',(1.4,.128,.037),.84,.12,.05),
 ('bluepaint','corrugated_iron',(.048,.34,1.75),.78,.23,.11),
 ('rope','rough_wood',(1.71,1.86,1.73),1.15,.008,1.7)]:
  lib.mat(name,color,texture,rough,metal,normal)
 for a,c,r,k,e in [
 ('chrome','bfc4c3',.236,.88,0),('alu','949b99',.39,.63,0),('bronze','98734a',.52,.53,0),
 ('black','13171d',.57,.032,0),('iv','ece8d6',.44,.08,0),
 ('steel','474d4f',.49,.69,0),('red','c53117',.44,.09,0),('rust_red','8d2716',.64,.16,0),
 ('redcan','e9130b',.4,.07,.05),('blue','1458d9',.38,.16,.094),('violet','9a26d8',.4,.09,.081),
 ('brightblue','086afa',.39,.11,.195),('brightviolet','b82df4',.36,.09,.19),
 ('brightgreen','13ec76',.26,.09,.46),('brightred','f21409',.29,.11,.55),
 ('lamp','fff2cd',.19,.03,2.06),('haz','f8a611',.48,.1,.011),
 ('gold','ffb31f',.22,.71,.194),('brass','ffc138',.27,.57,.12),('goldcap','ffcf1f',.27,.32,.17),
 ('teal','0c5961',.48,.15,0),('marine','154563',.39,.11,0),('canary','ffa812',.36,.12,.01),
 ('text','dfdacc',.81,.025,0),('graphite','303233',.49,.12,0),('tape','c99459',.39,.017,0),
 ('paper','f4eee1',.86,.01,0),('green','147956',.48,.14,0),('blueglass','698792',.18,.56,.08)]:
  lib.mat(a,c,None,r,k,1.,e)
def bolt(ob,p,r=.012,R=I,m='alu'):
 ob.cyl(p,r,r*.45,m,R,6)
def label(ob,p,w,h,R=I,m='paper'):
 ob.box(p,(w,h,.002),m,R)
 for i in range(13):
  x=w*(-.421+.046*i)
  ob.box(v3(p)+R@v3([x,-.059*h,.0012]),(w*(.016 if i%3 else .032),h*(.56 if i%4 else .64),.001),'black',R)
 for i in range(4):ob.box(v3(p)+R@v3([.286*w,.3*h-i*.15*h,.0012]),(.17*w,.03*h,.001),'graphite',R)
def hazard(ob,p,w,h,span=.096,R=I,base='goldpaint',mark='rubber'):
 p=v3(p)
 ob.rect(p,R[:,0]*w,R[:,1]*h,base,1.37)
 n=max(1,int(w/span/2.))
 t=w/(2*n)
 for j in range(n):
  x=-w*.5+2*t*j
  pts=v3([[x,-h/2,.001],[x+t,-h/2,.001],[x+1.75*t,h/2,.001],[x+.75*t,h/2,.001]])@R.T+p
  ob.quad(*pts,mark)
def barrel(lib,paint):
 ob=lib.mesh()
 ob.cyl((0,0,.263),.178,.514,paint,steps=30,tile=1.6)
 for z in [.013,.152,.371,.522]:
  ob.ring((0,0,z),.177,.009,'metal'if z in [.013,.522]else paint,steps=28,res=6)
 ob.cyl((0,0,.273),.179,.101,'ivory',steps=30,caps=False)
 ob.cyl((.078,.062,.529),.027,.013,'chrome',steps=9)
 ob.cyl((-.071,-.08,.526),.014,.01,'iron',steps=8)
 ob.cyl((0,0,.523),.161,.006,paint,steps=25)
 ob.cyl((0,0,.005),.17,.009,'rubber',steps=24)
 return ob
def crate(lib):
 ob=lib.mesh()
 # Wooden pallet, plank grain, diagonal struts, corner straps, and a shipping label.
 for x in [-.29,0,.29]:
  ob.box((x,0,.051),(.087,.676,.09),'planks',tile=.87,offset=(x,.3))
 for j in range(6):ob.box((0,(j-2.5)*.12,.101),(.724,.114,.042),'pale',tile=1.9,offset=(0,.135*j))
 ob.box((0,0,.358),(.64,.626,.493),'birch',tile=.81)
 for s in [-1,1]:
  for k in [-1,1]:
   ob.box((s*.31,k*.31,.369),(.065,.084,.512),'lumber',tile=.82,angle=pi/2)
   ob.box((s*.296,k*.315,.37),(.033,.081,.507),'metal',tile=1.4)
  for z in [.145,.593]:
   ob.box((s*.332,0,z),(.044,.689,.067),'pale',tile=.91,angle=pi/2)
   ob.box((0,s*.334,z),(.679,.047,.073),'planks',tile=.83)
  ob.box((0,s*.321,.366),(.62,.034,.066),'planks',ry(-s*.63),tile=1.2)
 for j in range(5):ob.box((0,(j-2)*.131,.623),(.676,.128,.039),'lumber',tile=1.71,offset=(.38,j*.166))
 for j in [-1,1]:
  ob.box((.285*j,0,.65),(.068,.691,.028),'pale',tile=.87,angle=pi/2)
  ob.box((0,j*.297,.651),(.51,.082,.031),'pale',tile=1.13)
  for k in [-1,1]:
   bolt(ob,(.289*j,k*.285,.667),.014)
   ob.box((.287*j,k*.355,.37),(.041,.009,.51),'iron',tile=.65)
 ob.box((0,0,.654),(.681,.076,.029),'pale',rz(.768),tile=.94)
 label(ob,(.127,-.097,.648),.14,.109,rz(.03))
 label(ob,(-.148,-.357,.411),.139,.095,rx(pi/2))
 return ob
def items(lib):
 # Padded packet, shipping tape, visible barcode, two cord handles.
 v=lib.mesh()
 v.box((0,0,0),(.313,.23,.234),'pack',tile=.69)
 for s in [-1,1]:
  v.box((s*.097,0,.001),(.032,.235,.239),'tape')
  v.box((0,s*.115,.052),(.313,.005,.015),'redpaint')
  v.curve([[s*.079,-.031,.113],[s*.071,-.025,.172],[s*.046,-.027,.197],[0,-.025,.198]],.007,'rope')
 v.box((0,0,.117),(.313,.029,.004),'tape')
 label(v,(.018,-.028,.121),.101,.065,rz(.029))
 label(v,(-.08,-.118,.011),.112,.076,rx(pi/2))
 lib.add('parcel',v)
 v=lib.mesh()
 v.box((0,0,0),(.273,.166,.013),'violet')
 v.box((0,0,.0068),(.267,.158,.005),'brightviolet')
 for k in [-1,1]:
  v.box((0,k*.067,.01),(.249,.006,.002),'paper')
 v.box((-.091,0,.012),(.016,.154,.003),'paper')
 label(v,(.077,.004,.013),.073,.085)
 v.ring((-.018,0,.013),.031,.005,'iv',steps=16)
 lib.add('ticket',v)
 v=lib.mesh()
 v.box((0,0,-.027),(.207,.171,.243),'redcan')
 for s in [-1,1]:
  v.cyl((s*.094,0,-.026),.031,.244,'redcan',steps=12)
  v.box((0,0,-.024+s*.116),(.224,.181,.026),'red')
  v.tube((.056*s,-.091,-.114),(-.059*s,-.091,.052),.012,'red')
  v.tube((.056*s,.091,-.114),(-.059*s,.091,.052),.012,'red')
  v.curve([[s*.085,.035,.079],[s*.084,.035,.133],[s*.07,.035,.143],[0,.035,.143]],.018,'redcan')
 v.cyl((-.057,-.044,.101),.04,.034,'black')
 v.cyl((-.057,-.044,.124),.03,.012,'haz')
 v.box((.031,-.093,-.035),(.071,.005,.063),'iv')
 v.box((.031,-.097,-.035),(.032,.005,.032),'red',ry(.75))
 lib.add('fuel',v)
 v=lib.mesh()
 # Large brass dock key with yellow floating keyring and machined teeth.
 v.ring((-.092,.0,0),.073,.022,'goldcap',steps=32,res=10)
 v.ring((-.092,.0,.016),.08,.006,'gold',steps=32,res=7)
 v.box((.062,0,0),(.207,.041,.028),'brass')
 v.box((.063,.012,.015),(.192,.014,.012),'goldcap')
 for x,y,w in [(.069,.037,.029),(.115,.061,.026),(.153,.048,.027)]:
  v.box((x,-y*.5,0),(w,y+.015,.029),'goldcap')
 v.cyl((-.006,0,.0),.036,.029,'gold',ry(pi/2))
 v.ell((-.146,.047,.016),(.022,.013,.011),'iv')
 lib.add('key',v)
 lib.add('crate',crate(lib))
 for name,paint in [('rusty_drum','rust'),('red_drum','redpaint'),('steel_drum','blueiron')]:
  lib.add(name,barrel(lib,paint))
def lever(lib,k):
 paint=('blue','violet')[k];grip=('brightblue','brightviolet')[k]
 o=lib.mesh()
 o.cyl((0,0,.031),.298,.061,'iron',steps=20)
 for i in range(8):
  x=cos(i*pi/4);y=sin(i*pi/4)
  bolt(o,(x*.261,y*.261,.065),.02)
 o.cyl((0,0,.166),.183,.24,'blueiron',steps=18,r2=.14)
 o.cyl((0,0,.147),.173,.074,paint,steps=18,r2=.155)
 o.box((0,0,.266),(.364,.336,.053),'metal')
 o.box((0,0,.298),(.359,.331,.021),paint)
 for s in [-1,1]:
  o.box((0,.099*s,.367),(.187,.054,.172),'iron')
  o.cyl((0,.094*s,.423),.094,.064,'steel',rx(pi/2))
  o.cyl((0,s*.149,.423),.064,.073,'chrome',rx(pi/2))
  o.cyl((0,s*.186,.423),.039,.016,'bronze',rx(pi/2),7)
  bolt(o,(.139*s,-.141,.313),.02)
 o.cyl((0,0,.422),.048,.31,'steel',rx(pi/2))
 o.box((0,-.166,.209),(.176,.017,.083),grip)
 lib.add(f'lever{k}',o)
 o=lib.mesh()
 o.cyl((0,0,0),.076,.108,'iron',rx(pi/2))
 o.tube((0,0,.025),(0,0,.411),.035,'chrome',16,r2=.024)
 o.cyl((0,0,.146),.047,.087,paint)
 o.cyl((0,0,.373),.045,.049,'iron')
 o.cyl((0,0,.432),.082,.227,grip,rx(pi/2),24)
 for s in [-1,1]:
  o.ring((0,s*.096,.432),.082,.009,paint,rx(pi/2),18)
  o.cyl((0,s*.114,.432),.056,.006,paint,rx(pi/2))
 o.box((0,0,.512),(.023,.119,.004),'iv')
 lib.add(f'handle{k}',o)
 o=lib.mesh()
 o.box((0,0,.016),(.947,.968,.034),'iron')
 o.box((0,0,.04),(.89,.919,.03),paint)
 for s in [-1,1]:
  o.box((s*.396,0,.058),(.066,.857,.02),grip)
  o.box((0,s*.409,.057),(.845,.079,.026),grip)
  for t in [-1,1]:bolt(o,(.399*s,.411*t,.076),.021)
 lib.add(f'pad{k}',o)
 o=lib.mesh();o.box((0,0,.037),(.739,.75,.073),'metal')
 o.box((0,0,.075),(.698,.702,.009),'blueiron')
 for j in [-2,-1,0,1,2]:
  o.box((j*.134,0,.084),(.054,.608,.015),paint)
  for t in (-1,1):o.box((j*.134,t*.237,.094),(.054,.04,.008),'iv')
 lib.add(f'scale{k}',o)
def cubicle(lib):
 o=lib.mesh()
 for s in [-1,1]:
  o.box((.48*s,.416,.74),(.123,.207,1.48),'iron')
  o.box((.465*s,.298,.701),(.082,.052,1.37),'alu')
  o.box((.467*s,.262,.389),(.101,.079,.786),'goldpaint')
  for j in range(4):o.box((s*.468,.217,.176*j+.089),(.104,.014,.069),'rubber',ry(.19*s))
  o.box((.461*s,.326,.074),(.181,.348,.148),'blueiron')
  o.tube((s*.663,.111,.04),(s*.663,.111,.52),.042,'goldpaint')
  o.cyl((s*.663,.111,.429),.043,.083,'rubber')
 o.box((0,.418,1.513),(1.161,.331,.228),'blueiron')
 o.box((0,.237,1.512),(1.077,.026,.165),'metal')
 hazard(o,(0,.215,1.571),.971,.062,.064,rx(pi/2))
 o.box((0,.371,1.636),(.821,.206,.026),'rubber')
 o.box((0,.194,1.474),(.608,.091,.11),'rubber')
 # Recessed receiving bay. A short, covered vestibule makes the opening navigable.
 o.box((0,1.146,.721),(1.091,.073,1.443),'iron',tile=.71)
 for s in (-1,1):
  o.box((s*.485,.791,.713),(.091,.807,1.426),'blueiron',tile=.77)
  o.box((s*.511,.924,.258),(.115,.916,.516),'concrete',tile=1.37)
  o.box((s*.512,.744,1.375),(.143,.859,.116),'iron',tile=.91)
  o.box((s*.542,.799,.153),(.103,.584,.28),'goldpaint',tile=.88)
  o.cyl((s*.53,1.212,.73),.056,1.46,'metal')
  for j in range(4):
   bolt(o,(s*.378,.211,1.448+.037*j),.012,rx(pi/2))
 o.box((0,.983,1.452),(1.239,1.215,.076),'wall',tile=1.07)
 for j in range(-4,5):
  o.box((j*.131,1.037,1.501),(.062,1.029,.031),'metal',tile=.86)
 o.box((0,1.539,1.497),(1.238,.037,.089),'iron',tile=1.17)
 o.box((0,.736,.01),(.908,.722,.017),'road')
 o.box((0,.264,.016),(.863,.654,.034),'metal')
 hazard(o,(0,-.034,.038),.844,.086,.059)
 lib.add('gateframe',o)
 o=lib.mesh()
 o.box((0,0,.688),(.853,.076,1.374),'orangedoor',tile=1.9)
 for i in range(14):
  o.box((0,-.046,.0976*i+.057),(.843,.037,.087),'orangedoor',rx(.124),tile=1.03,offset=(.43,.08*i))
  o.box((0,-.064,.0976*i+.102),(.842,.011,.012),'rust_red')
 o.box((0,-.064,.034),(.874,.072,.068),'rubber')
 o.box((0,-.093,.086),(.264,.022,.035),'alu')
 lib.add('shutter',o)
 for state,color in [(0,'brightred'),(1,'brightgreen')]:
  o=lib.mesh()
  o.box((0,.14,1.478),(.499,.036,.067),color)
  o.box((0,.358,1.66),(.711,.111,.028),color)
  for s in [-1,1]:
   o.box((.425*s,.267,.998),(.028,.039,.362),color)
  lib.add(f'beacon{state}',o)
 o=lib.mesh()
 o.box((0,0,.242),(.857,.824,.484),'concrete',tile=.84)
 for s in [-1,1]:
  o.box((0,s*.405,.34),(.88,.057,.197),'goldpaint')
  hazard(o,(0,.438*s,.337),.887,.139,.072,rx(-s*pi/2))
  o.box((s*.412,0,.096),(.095,.877,.186),'iron')
  o.tube((s*.292,-.251,.488),(s*.292,.251,.488),.02,'rust')
  for t in [-1,1]:bolt(o,(s*.293,t*.233,.51),.031)
 o.box((0,0,.489),(.863,.836,.041),'concrete')
 hazard(o,(0,0,.514),.843,.115,.071)
 lib.add('barrier',o)
def props(lib):
 palette(lib);items(lib);lever(lib,0);lever(lib,1);cubicle(lib)
if __name__=='__main__':
 from crew import materials
 lib=Library();materials(lib);props(lib);print(lib.total,lib.items)
