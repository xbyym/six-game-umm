from references import *
from stages3d import trajectory3d
from videoio import choose
from collections import Counter
assert three
def audit():
 rows=list(map(json.loads,open(W/'val.jsonl')))
 with ThreadPoolExecutor(10)as pool:
  list(pool.map(make,[(r,np.asarray(trajectory3d(r),'f')*320,[])for r in rows]))
  sizes=list(pool.map(make_pair,pairs0(rows)))
 print('3D validation',len(sizes),min(sizes),sum(k>=64 for k in sizes))
 assert len(sizes)==144 and min(sizes)>=64
 stat=Counter();cases=Counter()
 for r in rows:
  if r['game']!=F:continue
  with np.load(C/(r['uid']+'.npz'))as a:
   for case in json.loads(a['cases'].item()):
    name=case['name']
    cases[name]+=1
    if name=='key':
     which=a['side'][case['a']:case['b']]
     for k in [1,2]:stat[k]+=int((which==k).sum()>=12)
 print(cases,stat)
 if all((T/'frames'/r['uid']/'ok').exists()for r in choose(list(map(json.loads,open(W/'train.jsonl'))),'tiny')):
  tiny=choose(list(map(json.loads,open(W/'train.jsonl'))),'tiny')
  with ThreadPoolExecutor(10)as pool:list(pool.map(make,[(r,np.asarray(trajectory3d(r),'f')*320,[])for r in tiny]))
  print('overfit reference tests',len(tiny))
if __name__=='__main__':audit()
