"""Render fixed, paired tasks. All answer/counterfactual images stay outside model inputs.
Each endpoint carries separate audit-only object-ID counts. Repeated decoded frames reflect actual state holds.
"""
import os,sys,json,hashlib,shutil,time,concurrent.futures as cf,multiprocessing as mp
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from photostage import DockStage,ID,base,style
from world import R,F,D
from alternatives import alternatives
from videoio import choose
from sample import statekey
S,T,W,P,T3=[Path(os.environ[k])for k in ('S','T','GWORK','SAVE2','TMP2')]
assert os.getenv('REAL_STAGE')=='1' and S in (P/'real',P/'real/relight')
SHIFT=os.getenv('RELIGHT_STAGE')=='1'
truth=T3/'three'
tags=('blind','testC','keys')if SHIFT else ('dev','new','blind','val','testA','testB','testC','keys','train')
still=('dev','new','blind')
folder=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def read(tag):return list(map(json.loads,open(W/(tag+'.jsonl'))))
def write(p,b):
 tmp=p.with_suffix('.tmp-'+str(os.getpid()));tmp.write_bytes(b);tmp.replace(p)
def save(p,d):write(p,json.dumps(d,ensure_ascii=False,indent=1).encode())
def copyfile(a,b):
 if not b.exists():shutil.copy2(a,b)
 assert sha(a.read_bytes())==sha(b.read_bytes())
def prepare():
 assert not (S/'us'/'done.json').exists()
 for t in ['3e','3qev','3qe','3pev','3pe']:
  assert json.loads((P/'three/extra'/t/'finished.json').read_bytes())['updates']==5000,t
 for k in ('lance.safetensors','gen/Wan2.2_VAE.pth'):
  if not (T/k).exists():(T/k).symlink_to(T3/k)
  assert (T/k).resolve()==(T3/k).resolve()
 for tag in tags:
  f=tag+'.jsonl'
  for g in [W,S/'data']:copyfile(truth/'work'/f,g/f)
 for f in ['rules.json']+(['blind.npz']if SHIFT else ['new.npz','dev.npz','blind.npz']):copyfile(P/'three/data'/f,S/'data'/f)
 if not SHIFT:
  pick=dict(source='3ev',branch='us',parent_ev=str(P/'three/3ev/step-005000.pt'),parent_pure=str(P/'three/3pure/step-005000.pt'),input_3d='3D step 5000 for the same channel and backbone, no model selection on target tests',updates=5000)
  save(S/'selection.json',pick)
 else:
  copyfile(P/'real/data/templates.npz',W/'templates.npz')
  copyfile(W/'templates.npz',S/'data/templates.npz')
 (T/'semantics').mkdir(exist_ok=True)
 (T/'tiny_probes').mkdir(exist_ok=True)
 stagefiles=['materials.py','crew_assets.py','quality.py','cross_domain.py','camera.py','crew.py','fittings.py','photostage.py','geometry.py','quay.py','raster.cu','yard.py','atlas.py','compile_mesh.py','compile.sh','make_photo.py']
 code_hashes={f:sha((folder/f).read_bytes())for f in stagefiles}
 for src in ['world.py','stages3d.py','sample.py','three/alternatives.py']:
  code_hashes['../'+src]=sha((folder.parent/src).read_bytes())
 compiled={f:sha((base/f).read_bytes())for f in ['raster.so','compiled/palette.npy','compiled/mesh.npy','compiled/catalog.json','atlas.json','materials.json','crew.json','topology.json','maps-0.npy','maps-1.npy','sky.npy']}
 lock=dict(renderer='physical triangle rasterization with sunlight, shadows, BRDFs, photographed materials and matched perspective camera',
           shaders=code_hashes,binaries=compiled,size=[640,640],aa=2,frequency=4,frames=17,labels='exclusive audit file',encoder='OpenCV JPEG quality 97',object_codes=ID,relight=SHIFT,
           input_sha256={t:sha((W/(t+'.jsonl')).read_bytes())for t in tags})
 path=S/'data/photo-provenance.json'
 if path.exists():assert json.loads(json.dumps(lock))==json.loads(path.read_bytes())
 else:save(path,lock)
 print('Locked same sample order and rule assignments',lock['input_sha256'],flush=True)
def statistics(m):
 # Use hardware visibility, independent of colors and image matching.
 counts=cv2.calcHist([m],[3],None,[20],[0,20]).reshape(20).astype('i4')
 assert counts.sum()==640**2
 a=cv2.extractChannel(m,3)
 key=cv2.moments(cv2.compare(a,3,cv2.CMP_EQ),binaryImage=True)
 area=key['m00'];assert area==counts[3]
 return counts.tolist()+[round(key['m10']/area,3),round(key['m01']/area,3)]if area else counts.tolist()+[-1.,-1.]
def store(p,m,sem=True):
 ok,v=cv2.imencode('.jpg',m,[cv2.IMWRITE_JPEG_QUALITY,97]);assert ok
 b=v.tobytes();write(p,b)
 return (statistics(m),sha(b),sha(cv2.extractChannel(m,3)))if sem else None
def make_one(sc,io,r,category):
 l=r['l'];ru=R[r['code']];s=r['s'];sc.gate_override=None
 if category=='still':
  p=T/'images'/(r['image']+'.jpg')
  trace=T/'semantics'/(r['image']+'.json')
  if p.is_file()and trace.is_file():return 0
  z=sc.draw(l,ru,s,s,1.)
  audit=store(p,z)
  save(trace,dict(scene=style(r['game'],l),mask=audit[:2],id_sha256=[audit[-1]]))
  return 1
 uid=r['uid'];d=(T/('tiny_probes'if category=='tiny'else'frames')/uid)
 d.mkdir(exist_ok=True)
 if (d/'ok').exists():return 0
 tasks=[];counter={}
 if category!='tiny':
  p=d/'0.jpg';img=sc.draw(l,ru,s,s,1.)
  tasks=[io.submit(store,p,img)]
 for j,(s,z)in enumerate(zip(r['states'],r['states'][1:])):
  sc.gate_override=None
  if category!='tiny':
   for k in (1,2,3,4):
    p=d/f'{4*j+k}.jpg'
    if s==z:
     tasks.append(tasks[-1])
    else:
     m=sc.draw(l,ru,s,z,k*.25)
     tasks.append(io.submit(store,p,m))
  if s[4]:continue
  for key,y,gate in alternatives(l,ru,s,z,r['actions'][j],category!='tiny' and r['split']=='train'):
   sc.gate_override=gate
   name=str(j)+key+'.jpg'
   counter[name]=io.submit(store,d/name,sc.draw(l,ru,y,y,1.),False)
 for v in counter.values():v.result()
 if category!='tiny':
  assert len(tasks)==17
  info=[v.result()for v in tasks]
  for i,v in enumerate(tasks):
   if i>0 and tasks[i-1]is v:
    p=d/(str(i)+'.jpg');q=d/(str(i-1)+'.jpg')
    if p.is_file():assert sha(p.read_bytes())==info[i][1]
    else:os.link(q,p)
  save(d/'objects.json',dict(scene=style(r['game'],l),frames=[v[:2]for v in info],id_sha256=[v[2]for v in info],alternatives=list(counter)))
 n=len(set(tasks))+len(counter);write(d/'ok',str(n).encode())
 return n
def batch(tag):
 if tag=='tiny':return choose(read('train'),'tiny'),'tiny'
 if tag in still:
  use={}
  for r in read(tag):use.setdefault(r['image'],r)
  return list(use.values()),'still'
 return read(tag),'clip'
def render(rank,ngpu,splits):
 sc=DockStage(dev=rank,ss=2,relight=SHIFT)
 probe=json.loads((S/'data/photo-provenance.json').read_bytes())
 assert bool(probe['relight'])==SHIFT
 start=time.monotonic()
 with cf.ThreadPoolExecutor(max_workers=4)as pool:
  for k in splits:
   rows,kind=batch(k);rows=rows[rank::ngpu]
   n=0
   for i,r in enumerate(rows):
    n+=make_one(sc,pool,r,kind)
    if not rank and (i==0 or (i+1)%500==0):print('rank',rank,k,i+1,len(rows),'frames',n,'seconds',round(time.monotonic()-start,1),flush=True)
   print('complete',rank,k,len(rows),n,round(time.monotonic()-start,1),flush=True)
def main():
 cv2.setNumThreads(1)
 if 'prepare'in sys.argv:prepare()
 todo=[t for t in sys.argv[1:]if t!='prepare']
 if not todo:return
 assert all(t in tags or t=='tiny'and not SHIFT for t in todo)
 n=int(os.getenv('RENDER_GPUS','6'))
 if n==1:render(0,1,todo)
 else:
  ctx=mp.get_context('spawn')
  with cf.ProcessPoolExecutor(n,mp_context=ctx)as pool:
   children=[pool.submit(render,i,n,todo)for i in range(n)]
   for f in children:f.result()
 for tag in todo:
  entries,kind=batch(tag)
  for r in entries:
   if kind=='still':assert (T/'semantics'/(r['image']+'.json')).exists()
   else:assert (T/('tiny_probes'if kind=='tiny'else'frames')/r['uid']/'ok').exists()
  (T/'frames'/(tag+'.ready')).touch()
  print('Committed',tag,len(entries),flush=True)
if __name__=='__main__':main()
