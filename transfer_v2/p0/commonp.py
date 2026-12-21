"""P0. Event classes, immutable input and output locations, and the only discrete data interface."""
import os,sys,csv,io,hashlib,json,time,shutil,math
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from world import D,F,classes,INDEX,A,R,seq
X,Z,S,T,W,base,domainroot,main,inputs,DL=[Path(os.environ[k])for k in ('X','SAVE2','S','T','GWORK','PROOT','PRESULT','MAINT','DATASOURCE','PDL')]
code=X/'p0';pname=os.environ['PDOMAIN'];extra=domainroot.name=='challenge'
assert pname in ('three','real') and domainroot.parent==base==Z/'p0'
assert S==Z/pname and T.parent.name=='p0'
report=domainroot/'report';archive=domainroot/'states';jobs=domainroot/'runs';data=domainroot/'data'
branches=('implicit','pred','oracle')
trained=('pred','oracle')
use={tag:tag for tag in branches}
from_net=use.copy()
sections=['challenge']if extra else['testA','testB','testC','keys']
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def compact(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),default=lambda n:n.item()).encode()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while b:=f.read(16<<20):h.update(b)
 return h.hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,data,mutable=False):
 if p.is_file()and p.read_bytes()==data:return
 assert mutable or not p.exists(),p
 p.parent.mkdir(exist_ok=True,parents=True)
 f=p.with_name(p.name+'.part'+str(os.getpid()));f.write_bytes(data);f.replace(p)
def save(p,v,mutable=False):write(p,compact(v),mutable)
def csvsave(p,li,mutable=True):
 b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for q in li for k in q)))
 w.writeheader();w.writerows(li);write(p,b.getvalue().encode('utf-8-sig'),mutable)
def link(target,p):
 if not p.is_symlink():
  assert not p.exists(),p
  p.symlink_to(target)
 assert p.resolve(strict=True)==target.resolve(strict=True)
def uid(tag):
 assert tag in branches
 return 'p0-'+tag
def original():
 return S/'extra/3e'
def parent():return Path(read(original()/'config.json')['init'])
def source(tag):
 return original()if tag=='implicit'else base/pname/'runs'/uid(from_net[tag])
def crt(tag):return source(tag)/'step-005000.pt'
def event(v):
 # Canonical joint labels, including all simultaneous events, are categorical.
 return tuple(sorted(v))
codes=[(g,event(e))for g in [D,F]for e in classes[g]]
book={v:i for i,v in enumerate(codes)}
primitives=[(g,t)for g in (D,F)for t in ['none',*sorted({v for ev in classes[g]for v in ev})]]
assert len(book)==len(codes)==32 and len(primitives)==13
def to_int(g,evs):
 return [book[g,event(v)]for v in evs]
def table():
 # Selector rows index categorical labels. Never concatenate this matrix to generator activations.
 x=np.zeros((2*len(codes),2*len(primitives)),dtype=np.float32)
 for j in range(2):
  for v,i in book.items():
   g,ev=v
   for part in ev or ['none']:
    x[j*len(codes)+i,j*len(primitives)+primitives.index((g,part))]=1/math.sqrt(max(len(ev),1))
 assert len(set(map(tuple,x)))==64 and np.allclose(np.linalg.norm(x,axis=1),1)
 return x
def initialize_codes():
 # No teacher vectors are used. Coarse constants match the order of magnitude of the native activations.
 m=np.ones((36,2,1,1),'f');m[:,0]=1.5
 m[16:24,1]=2.;m[24:30,1]=3.5;m[30:,1]=np.asarray([5,6,11,11,7,5],'f')[:,None,None]
 return np.random.default_rng(536932).standard_normal((len(primitives)*2,36,2,2,128),dtype=np.float32)*m
def block_key(r):
 return r['image'],r['game'],r['rule'],tuple(r['actions'])
def plan_def():
 return dict(classes=codes,primitives=primitives,slots=2,shape=list(initialize_codes().shape),params=int(initialize_codes().size),initial=sha(initialize_codes().tobytes()),selector=sha(table().tobytes()),version=1)

def istrain(tag):return tag in trained and not extra
def evals(tag):
 if tag=='oracle':raise ValueError('Training and validation only')
 return ([('fast',i)for i in range(0,5001,500)]+[('val',5000)]if istrain(tag)else[])+[(s,5000)for s in sections]
def phase_id(phase,step=5000):return f'{phase}-{step:06d}'
def metrics_home(tag):
 if tag=='previous':return S/'handoff/runs/h-3e-base'if extra else original()
 return jobs/uid(tag)
def rgb_home(tag):
 if tag=='previous':return inputs/'rgb'/('h-3e-base' if extra else'3e')
 return T/'rgb'/uid(tag)
def audit_file(tag,ph,step=5000):return report/'items'/tag/(phase_id(ph,step)+'.json')
def logical(x):
 return all(v for v in x if v is not None)if any(v is not None for v in x)else None
