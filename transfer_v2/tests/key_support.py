"""Visibility support of both key owners, independent of generated images."""
from references import *
def support(r):
 with np.load(C/(r['uid']+'.npz'))as a:
  side=a['side']
  cases=[q for q in json.loads(a['cases'].item())if q['name']=='key']
  assert len(cases)>0 and cases[0]['j']==0
  out=[]
  for j,c in enumerate(cases):
   assert c['j']==j
   x=side[c['a']:c['b']]
   n,p,q=len(x),int((x==1).sum()),int((x==2).sum())
   out.append((n,p,q))
 return r['kind'],out
data=list(map(json.loads,open(W/'keys.jsonl')))
with ThreadPoolExecutor(12)as pool:stats=list(pool.map(support,data))
result={}
for k,n in [('pickup',1000),('far',600),('repeated',400)]:
 a=[m for t,m in stats if t==k]
 assert len(a)==n
 first=[v[0]for v in a]
 def eligible(x):return x[0]>=48 and min(x[1:])>=12
 assert min(y[0]for y in first)>=48
 result[k]=dict(n=n,visible_first=sum(map(eligible,first)),min_first=np.min(first,axis=0).tolist(),all_actions=sum(map(len,a)),visible_all=sum(eligible(t)for v in a for t in v),four=sum(len(v)==4 for v in a),visible_four=sum(len(v)==4 and all(map(eligible,v))for v in a))
 print(k,result[k],flush=True)
(S/'data'/'key-support.json').write_text(json.dumps(result,indent=1))
