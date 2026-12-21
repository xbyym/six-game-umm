"""Enumerate valid rule masks, recompute the complete understanding table and audit all labeled states.
Includes independent invariants from each game's fixed mechanics. No predictions or tuning.
"""
from sample import accept
from world import *
from collections import Counter
import multiprocessing as mp
S=Path(os.environ['S']);W=Path(os.environ['GWORK'])
def batch_validate(chunk):
 totals=Counter()
 for r,y,post,pre in chunk:
  l=r['l'];t=R[r['code']];st=tuple(r['s']);g=t['game']
  assert accept(t,st)
  assert np.array_equal(pre,endstate(l,t,st))
  y0,z0=targets(l,t,st)
  assert y.tolist()==y0 and post.tolist()==z0
  assert len(post)==42 and all((v<0)==all(m==-100 for m in z) for v,z in zip(y0,z0))
  if g==D and l['leverB']>=0:assert around(l['lever'],l['leverB'])!=2
  if g==F:assert l['npc']!=st[0]
  totals['origins']+=1
  for i,(label,v)in enumerate(zip(y0,z0)):
   single=i<6;prior=pre if single else z0[(i-6)//6];action=i%6
   assert label>=0 if single else bool(prior[-2 if g==F else -1])==(label<0)
   if label<0:totals['masked_terminal']+=1;continue
   totals['single'if single else 'pair']+=1
   events=set(classes[g][label])
   m=sum(v[j]<<j for j in range(4))
   assert accept(t,(0,m))
   if g==F:
    assert all(v[j]>=prior[j] for j in range(4))
    assert sum(v[4:7])==1 and v[6]==v[7] and v[8]==on(t,m)
    assert bool(v[7])==bool(prior[5] and prior[8] and action==A.index('up'))
    assert ('depart'in events)==bool(v[7])
    for j,ev in enumerate(EVENTS):
     assert (ev in events)==bool(v[j]!=prior[j])
     if ev in events:assert action==A.index('interact')
   if g==D:
    assert v[6]==on(t,m)
    assert ('gate_open'in events)==bool(v[6]and not prior[6])
    assert ('gate_closed'in events)==bool(not v[6]and prior[6])
    for j,k in [(1,'lever'),(3,'leverB')]:
     assert (k+'_down'in events)==bool(v[j]and not prior[j])
     assert (k+'_reset'in events)==bool(not v[j]and prior[j])
 return totals
def audit():
 summary={}
 with mp.get_context('fork').Pool(10)as pool:
  for tag in ['new','dev','blind','train']:
   rows=list(map(json.loads,open(W/(tag+'.jsonl'))))
   observed=defaultdict(set)
   for r in rows:observed[r['code']].add(r['s'][1])
   legal={code:{i for i in range(16)if accept(R[code],(0,i))}for code in observed}
   assert all(v<=legal[k]for k,v in observed.items())
   total=sum(map(len,legal.values()));covered=sum(map(len,observed.values()))
   z=dict(rules=len(observed),possible_masks=total,covered_masks=covered,missing=total-covered)
   if tag!='train':
    gt=dict(np.load(S/'data'/(tag+'.npz')))
    chunks=list(zip(rows,gt['y'],gt['post'],gt['pre']));counter=Counter()
    for results in pool.imap_unordered(batch_validate,[chunks[i:i+256]for i in range(0,len(rows),256)]):counter.update(results)
    z.update(counter)
    assert z['origins']==len(rows) and z['single']==6*len(rows) and z['pair']+z['masked_terminal']==36*len(rows)
   summary[tag]=z
   print(tag,z,flush=True)
 p=S/'data'/'all-transitions.json'
 if p.exists():assert json.loads(p.read_text())==summary
 else:p.write_text(json.dumps(summary,indent=1))
if __name__=='__main__':audit()
