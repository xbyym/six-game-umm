"""The cache stores only visual tokens and the selected event positions."""
from pathlib import Path
import numpy as np,os,json,hashlib
from latents import training,T,W,S
from world import A,INDEX
def index():
 rows=training()
 visual={};pair={};vix=[];pix=[];inp=[];jobs=[]
 for i,r in enumerate(rows):
  ri=INDEX[(r['game'],r['rule'])]
  pre=(r['image'],ri)
  if pre not in visual:
   visual[pre]=len(visual);vix.append(i)
  v=visual[pre];a,b=[A.index(k)for k in r['actions']]
  prompt=(v,a,b)
  if prompt not in pair:
   pair[prompt]=len(pair);pix.append(i)
   jobs.append([v,a,6+a*6+b])
  inp.append([v,pair[prompt]])
 f=T/'features';f.mkdir(exist_ok=True)
 for k,z in [('vix',vix),('pix',pix),('jobs',jobs),('index',inp)]:np.save(f/(k+'.npy'),np.asarray(z,dtype=np.int32))
 info=dict(n=len(rows),visual=len(vix),prompt=len(pix),data=hashlib.sha256((W/'blocks.jsonl').read_bytes()).hexdigest())
 (f/'info.json').write_text(json.dumps(info))
 print(info,flush=True)
def dims(kind):
 return {'native':(36,2,531,2,128),'projected':(36,531,128),'q27':(36,402,128)}[kind]
def specs(kind):
 v=list(dims(kind));t=2 if kind=='native' else 1
 v[t]-=2;e=v.copy();e[t]=2
 return tuple(v),tuple(e)
def create(task):
 f=T/'features'
 stats=json.loads((f/'info.json').read_text())
 kinds=['q27']if task[0]=='q'else ['native','projected']
 for k in kinds:
  folder=f/task/k;folder.mkdir(exist_ok=True,parents=True)
  v,e=specs(k)
  spec={'visual.bf16':stats['visual']*int(np.prod(v))*2,'events.bf16':stats['prompt']*int(np.prod(e))*2,'done.u8':stats['prompt' if k=='q27'else 'visual']}
  for name,n in spec.items():
   p=folder/name
   if not p.exists():
    with p.open('wb')as h:h.truncate(n)
   assert p.stat().st_size==n
  print(folder,sum(spec.values())/2**30,'GiB')
def arrays(task,kind,mode='r'):
 f=T/'features';folder=f/task/kind
 stats=json.loads((f/'info.json').read_text())
 v,e=specs(kind)
 return (np.memmap(folder/'visual.bf16',mode=mode,dtype=np.int16,shape=(stats['visual'],*v)),np.memmap(folder/'events.bf16',mode=mode,dtype=np.int16,shape=(stats['prompt'],*e)),np.memmap(folder/'done.u8',mode=mode,dtype='uint8'))
if __name__=='__main__':index()

def events(task,kind):
 # Intentionally do not map visual.bf16 anywhere in the E-only training path.
 f=T/'features';folder=f/task/kind
 stats=json.loads((f/'info.json').read_text())
 _,e=specs(kind)
 assert e[2 if kind=='native'else 1]==2
 return (np.memmap(folder/'events.bf16',mode='r',dtype=np.int16,shape=(stats['prompt'],*e)),np.memmap(folder/'done.u8',mode='r',dtype='uint8'))
