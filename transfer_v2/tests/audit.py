from sample import *
import sys,os,hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
def write(o,name):
 p=S/'data'/name;p.write_text(json.dumps(o,ensure_ascii=False,indent=2))
def check():
 groups=defaultdict(set)
 results={}
 for g,rs in CAT.items():
  sig=set()
  for r in rs:
   guard=r['guard'];vis=list(range(16))
   if guard and (g==F or guard[2]):
    vis=[m for m in range(16) if not m>>guard[0]&1 or m>>guard[1]&1]
   vector=tuple((on(r,m),tuple(allowed(r,m,k) for k in range(4))) if m in vis else None for m in range(16))
   vector=(vector,bool(guard and guard[2]))
   assert vector not in sig,(r,vector)
   sig.add(vector)
   assert any(on(r,m) for m in vis)
   if (g,r['rule']) in OLD:assert r['group']=='A'
  assert Counter(r['group'] for r in rs)==dict(A=56,B=20,C=20)
  ops=['同真','恰好','未',' 且',' 或','禁止','自动']
  for op in ops:
   if any(op in r['rule'] for r in rs):assert any(op in r['rule'] and r['group']=='A' for r in rs)
  results[g]={'distinct':len(sig)}
 images=defaultdict(set);layouts=defaultdict(set);task_sets=defaultdict(set)
 for tag in ['new','dev','blind','train','val','testA','testB','testC','keys']:
  sp=dict(new='train',dev='val',blind='test',train='train',val='val').get(tag,'test')
  items=list(map(json.loads,open(W/(tag+'.jsonl'))))
  counts=Counter();pmap=defaultdict(list);ev=Counter();ig=Counter()
  if tag in ['dev','new','blind']:labels=np.load(S/'data'/(tag+'.npz'))
  for i,u in enumerate(items):
   r=R[u['code']];g=r['game'];l=u['l'];s=u['s'];kind=u['group']
   assert u['ri']==r['ri'] and r['group']==kind and r['rule']==u['rule'] and accept(r,s)
   if tag=='train':assert kind=='A'
   if tag in ['new','dev','val']:assert kind!='C'
   if tag.startswith('test'):assert kind==tag[-1]
   counts[u['code']]+=1
   layouts[sp].add(u['layout']);images[sp].add(u['image'])
   if 'uid' not in u:
    if i%101==0:
     y,z=targets(l,r,tuple(s));assert np.array_equal(y,labels['y'][i]) and np.array_equal(z,labels['post'][i])
    continue
   sts,evs=seq(l,r,tuple(s),[A.index(a)for a in u['actions']])
   assert [list(a)for a in sts]==u['states'] and evs==u['events']
   assert all(a in classes[g] for a in evs)
   if tag=='keys':
    assert ('key' in evs[0])==(u['kind']=='pickup')
    assert (bool(s[1]&1)==(u['kind']=='repeated'))
   if u['pair']:pmap[u['pair']].append(u)
   for a,z,es in zip(sts,sts[1:],evs):
    if g==F:assert ('key' in es)==(not a[1]&1 and bool(z[1]&1)) and a[1]&z[1]==a[1]
    ev.update(es)
   ig[u.get('kind')]+=1
   t=(u['image'],u['rule'],*u['actions'])
   assert t not in task_sets[sp],(tag,t)
   task_sets[sp].add(t)
  for pp in pmap.values():
   a,b=pp
   assert all(a[k]==b[k]for k in ['l','s','image','actions','layout']) and a['rule']!=b['rule'] and a['events']!=b['events']
  if tag=='keys':assert ig['pickup']==1000 and ig['far']==600 and ig['repeated']==400 and sum('key'in u['events'][0]for u in items)==1000
  if tag.startswith('test'):assert len(pmap)==1000 and len(counts)==(112 if tag=='testA' else 40)
  results[tag]=dict(n=len(items),nrules=len(counts),pairs=len(pmap),rules=counts,events=ev,kind=ig)
  print(tag,len(items),len(counts),len(pmap),dict(ig),flush=True)
 for a,b in it.combinations(['train','val','test'],2):
  assert not layouts[a]&layouts[b]
  assert not images[a]&images[b]
  assert not task_sets[a]&task_sets[b]
 results['splits']={k:dict(layouts=len(v),images=len(images[k]))for k,v in layouts.items()}
 write(results,'coverage.json')
 print('partitions and event semantics OK',flush=True)
def render_audit():
 import cv2
 cv2.setNumThreads(1)
 def get(u):
  d=T/'frames'/u['uid'];assert (d/'ok').exists() and (d/'16.jpg').exists()
  return hashlib.sha256((d/'0.jpg').read_bytes()).hexdigest()
 hhs=defaultdict(set)
 for sp,tags in [('train',['train']),('val',['val']),('test',['testA','testB','testC','keys'])]:
  for tag in tags:
   items=list(map(json.loads,open(W/(tag+'.jsonl'))))
   with ThreadPoolExecutor(14)as pool:hh=list(pool.map(get,items))
   pmap=defaultdict(list)
   for i,u in enumerate(items):
    if u['pair']:pmap[u['pair']].append(hh[i])
   assert all(len(a)==2 and a[0]==a[1] for a in pmap.values())
   hhs[sp].update(hh)
   print('jpeg',tag,len(set(hh)),len(pmap),flush=True)
 for a,b in it.combinations(hhs,2):assert not hhs[a]&hhs[b]
 print('all paired inputs byte identical, splits isolated')
if __name__=='__main__':
 if 'images' in sys.argv:render_audit()
 else:check()
