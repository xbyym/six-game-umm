"""Audit-ready matched comparisons. Never treat four time points in one clip as four independent layouts."""
from pathlib import Path
from collections import defaultdict
import hashlib,os,json,sys,math
import numpy as np
from functools import lru_cache
from understanding import dump,writecsv,load,rows,S,T,W

def groupname(rows):
 return [(v['game'],v['layout']) for v in rows]
def matched(sample1,sample0,fields,rep=4000):
 # Layout-cluster percentile intervals stratified by scene. Rows must refer to exactly the same units.
 assert sample0.keys()==sample1.keys() and sample0
 order=sorted(sample0)
 assert all(groupname([sample1[i]])==groupname([sample0[i]]) for i in order)
 A=[sample1[k] for k in order];B=[sample0[k] for k in order];data=[]
 groups={}
 for names in fields:
  name,field=names
  ids=np.asarray([j for j,(a,b) in enumerate(zip(A,B))if a[field]is not None and b[field]is not None],dtype=int)
  if not len(ids):continue
  x=np.array([A[j][field]for j in ids],dtype='i4')
  y=np.array([B[j][field]for j in ids],dtype='i4')
  assert not ((x<0)|(x>1)|(y<0)|(y>1)).any()
  z=x-y
  labs=groupname([A[j] for j in ids])
  by=defaultdict(dict)
  for (game,key),v in zip(labs,z):
   if key not in by[game]:by[game][key]=[0,0]
   by[game][key][0]+=int(v)
   by[game][key][1]+=1
  rng=np.random.default_rng(20261219)
  total=np.zeros((rep,2),dtype='i4')
  for game in sorted(by):
   s=np.array([by[game][k] for k in sorted(by[game])],dtype='i4');n=len(s)
   for start in range(0,rep,250):
    sl=slice(start,min(start+250,rep))
    indexes=rng.integers(n,size=(sl.stop-start,n),dtype=np.int32)
    total[sl]+=s[indexes].sum(axis=1,dtype='i4')
  delta=total[:,0]/total[:,1]
  lo,hi=np.quantile(delta,[.025,.975])
  data.append(dict(metric=name,n=len(x),layouts=sum(map(len,by.values())),a=int(x.sum()),b=int(y.sum()),a_fraction=float(x.mean()),b_fraction=float(y.mean()),won=int((z>0).sum()),lost=int((z<0).sum()),difference=float(z.mean()),lower=float(lo),upper=float(hi),rep=rep))
 return data
def units(path,subset=None):
 raw=load(path)
 if path.stem.startswith('keys-'):
  result={}
  for r in raw['records']:
   probes=[p for p in r['probes']if p['name']=='key']
   assert probes and probes[0]['j']==0
   first=probes[0];success=r['kind']=='pickup'
   own=[p['ownership']for p in probes]
   keep=all(own)if len(own)==4 and None not in own else None
   result[r['uid']]=dict(game=r['game'],layout=r['layout'],pickup=first['ok'] if success else None,ownership=own[0]if success else None,persistence=keep if success else None,far=first['ok']if r['kind']=='far'else None,repeated=first['ok']if r['kind']=='repeated'else None)
  return result
 return {x['pair']:x for x in raw['pairs'] if x['pair'] and (subset is None or x['pair'] in subset)}
def paired_scores(A,B,rep=4000):
 s=units(A);t=units(B,set(s))
 assert s and set(s)==set(t)
 keys=A.stem.startswith('keys')
 fields=[('pickup','pickup'),('ownership','ownership'),('ownership_4','persistence'),('far','far'),('repeated','repeated')]if keys else [('strict','strong'),('closer','ok'),('opposite','flipped'),('event','under')]
 groups=[('total',list(s))]
 if not keys:
  for g in ['dock','ferry_npc']:
   groups.append((g,[k for k,x in s.items() if x['game']==g]))
  if 'ablate' in A.stem:
   for v in 'ABC':groups.append((v,[k for k,x in s.items() if x['group']==v]))
 result=[]
 for scope,ids in groups:
  if not ids:continue
  for m in matched({k:s[k]for k in ids},{k:t[k]for k in ids},fields,rep):
   result.append(dict(A=A.parent.parent.name,B=B.parent.parent.name,phase=A.stem,reference=B.stem,scope=scope,**m))
 return result
def base_ablation(d,step):
 # Compare the same prespecified 100 pairs per group and game. Never re-sample based on a model's scores.
 from videoio import choose
 ref=d/'records'/('ablate-'+step+'.json')
 if ref.exists():return ref
 chosen=choose(rows(W/'manifest.jsonl'),'ablate')
 ix={r['uid']for r in chosen};assert len(ix)==1200
 p=[];r=[]
 for k in 'ABC':
  batch=load(d/'records'/f'test{k}-{step}.json')
  p.extend(x for x in batch['pairs']if x['a']in ix and x['b']in ix)
  r.extend(x for x in batch['records']if x['uid']in ix)
 assert len(p)==600 and len(r)==1200
 dump(ref,dict(records=r,pairs=p));return ref
def jobs():
 def path(t,phase):
  step='010000' if t[:1]in ['G','S']else '005000'
  return S/t/'records'/(phase+'-'+step+'.json')
 tasks=[('3ev','3pure'),('pixel','3ev'),('pixel','3pure')]
 for first,second in tasks:
  for step in range(0,5001,500):
   a,b=[S/t/'records'/f'fast-{step:06}.json'for t in (first,second)]
   if a.exists()and b.exists():yield a,b
 for prefix in ['O','F','FS','G','S']:
  tasks.extend([(prefix+x,prefix+y)for x,y in [('1','2'),('3','2'),('3','1')]])
 for k in '123':
  tasks.extend([(a+k,b+k)for a,b in [('F','O'),('FS','F'),('G','F'),('S','G')]])
  tasks.extend([('F'+k,'F0'),('G'+k,'G0'),('S'+k,'G0'),('S'+k,'FS'+k)])
 tasks.append(('G0','F0'))
 for a,b in tasks:
  for phase in ['testA','testB','testC','keys']:
   x,y=path(a,phase),path(b,phase)
   if x.exists()and y.exists():yield x,y
 for x in sorted(S.glob('*/records/ablate-*-*.json')):
  step=x.stem.split('-')[1]
  yield x,base_ablation(x.parent.parent,step)
def all_contrasts():
 result=[];c=S/'report/matched';c.mkdir(exist_ok=True,parents=True)
 for a,b in jobs():
  p=c/(a.parent.parent.name+'-'+b.parent.parent.name+'-'+a.stem+'.json')
  if not p.exists()or min(p.stat().st_mtime-a.stat().st_mtime,p.stat().st_mtime-b.stat().st_mtime)<0:
   print('compare',a.parent.parent.name,b.parent.parent.name,a.stem,flush=True)
   values=paired_scores(a,b);dump(p,values)
  result.extend(load(p))
 if result:
  dump(S/'report/contrasts.json',result);writecsv(S/'report/contrasts.csv',result)
 print('matched',len(result))
if __name__=='__main__':all_contrasts()
