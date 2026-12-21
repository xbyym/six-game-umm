"""Independently reconstruct the complete training movement stream from the current RGB and pressed keys."""
from commonp import *
from references import rgb
from trace_audit import track
from stages3d import detect,proj,plane,trajectory3d
from world import move,on
def first_offset(clip,block,expected,y):
 k=block*2
 g,l,states=clip['game'],clip['l'],clip['states']
 assert np.allclose(np.asarray(trajectory3d(clip)[4*k:4*k+9]),y,atol=2e-7,rtol=1e-7)
 order=np.where(np.linalg.norm(expected-y,axis=1)>1.e-5)[0]
 if not len(order):return 'aligned'
 if states[k][-1]:return 'terminal_block'
 i=order[0];assert i>0
 j=k+(i-1)//4
 s=states[j];next0=states[j+1]
 p,m,c,d,w=s
 a=A.index(clip['actions'][j])
 if w:return 'terminal_tail'
 if 'depart'in clip['events'][j]:return 'departure'
 assert a<4 and next0[0]==p,(clip['uid'],j,clip['actions'],s,next0)
 target=move(p,a)
 if g==F:
  if a==0 and p==l['x']:
   assert not on(R[clip['code']],m)
   return 'departure_denied'
  if target==l['npc']:return 'npc'
  assert target==p or target>=21
  return 'boundary'
 if p==target:return 'boundary'
 if target in (c,d):return 'cannot_push'
 if target in l['walls']:return 'wall'
 if target in (l['lever'],l['leverB']):return 'lever'
 assert target==l['gate']and not on(R[clip['code']],m)
 return 'gate_closed'
def run():
 assert not extra
 ck=read(data/'checks.json')
 assert digest(W/'templates.npz')==ck['templates']and digest(T/'gen/plan.npz')==ck['latents']['plan.npz']
 assert digest(W/'blocks.jsonl')==ck['blocks']
 b=[r for r in rows(W/'blocks.jsonl')if r['split']=='train']
 clips={r['uid']:r for r in rows(W/'manifest.jsonl')if r['split']=='train'}
 bank=dict(np.load(W/'templates.npz'));plan=dict(np.load(T/'gen/plan.npz'))
 anchors=read(W/'anchors.json')
 n=len(b)
 assert n==40000
 unique={q['image']:q for q in b}
 def locate(x):
  im,k=x;f=T/'frames'/k['clip']/(str(k['block']*8)+'.jpg')
  assert digest(f)==im
  y=detect(rgb(f),k['game'],bank)
  assert np.allclose(y,anchors[im],atol=1e-5,rtol=1e-7)
  return im,tuple(y)
 with ThreadPoolExecutor(8)as pool:xy=dict(pool.map(locate,unique.items()))
 assert len(xy)==len(unique)
 eye=np.eye(6,dtype=bool);counts=Counter();causes=Counter()
 for j,q in enumerate(b):
  clip=clips[q['clip']];s=clip['states'][2*q['block']]
  game=q['game'];root=xy[q['image']]
  assert np.array_equal(plan['act'][j],eye[[A.index(a)for a in q['actions']]])
  expected=track(game,tuple(q['actions']),root)
  given=plan['route'][j]
  assert np.array_equal(given[0,-1],given[1,0])
  path=np.concatenate([given[0],given[1,1:]])
  assert np.array_equal(path,expected),(j,q['uid'],given,expected)
  assert np.array_equal(plan['xy'][j],np.array(q['xy'],'f'))
  k='terminal'if s[-1]else'active'
  counts[game,k,'blocks']+=1
  if k=='active':counts[game,k,'start_match']+=int(np.linalg.norm(expected[0]-proj(plane(game,s[0]))/640)<1e-5)
  diff=first_offset(clip,q['block'],expected,plan['xy'][j]);causes[game,k,diff]+=1
  counts[game,k,'path_vs_target']+=int(diff!='aligned')
 summary=[]
 for g in [D,F]:
  for k in ['active','terminal']:
   if not counts[g,k,'blocks']:continue
   summary.append(dict(domain=pname,game=g,condition=k,**{p:counts[g,k,p] for p in ('blocks','start_match','path_vs_target')}))
 assert sum(z['blocks']for z in summary)==40000
 differences=[dict(domain=pname,game=g,condition=k,reason=t,blocks=n)for (g,k,t),n in sorted(causes.items())]
 csvsave(report/'train-route-causes.csv',differences)
 status=dict(reasons=differences,inputs=digest(data/'checks.json'),unique=len(unique),plan=ck['latents']['plan.npz'],rows=n,reproduced=n,summary=summary)
 save(report/'train-route.json',status,True);csvsave(report/'train-route.csv',summary)
 print('Training movement controls',pname,len(unique),summary,flush=True)
if __name__=='__main__':run()
