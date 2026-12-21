from world import *
import math
W=Path(os.environ['GWORK']);T=Path(os.environ['T']);S=Path(os.environ['S'])
base=json.loads((Path(os.environ['OLD'])/'generation/layouts.json').read_text())
legacy={(x['l']['x'],coord(x['l']['npc'])):x['split'] for x in base if x['game']==F}
geometry=defaultdict(list)
for x in range(1,6):
 for n in range(21):
  if n==x:continue
  h=int(digest((x,n)),16)%10
  sp=legacy.get((x,n),'train' if h<6 else 'val' if h<8 else 'test')
  geometry[sp].append((x,n))
def form(q,r,split,old=False,force=''):
 # Start episodes from any valid snapshot, including visible carried items.
 if r['game']==F:
  cand=geometry[split]
  if force in ('key_up','key_blocked'):cand=[a for a in cand if around(*a)==1]
  x,npc=q.choice(cand)
  p=q.choice([i for i in range(21) if i!=npc])
  if force in ('up','key_up','key_blocked','cargo_up'):p=x
  if force in ('key','repeated'):p=q.choice([i for i in NEIGH[npc] if i<21])
  if force=='far':p=q.choice([i for i in range(21)if around(i,npc)>1])
  pool=[j for j in range(21)if j not in (npc,x)]
  if force in ('cargo_up','cargo'):
   near=[j for j in pool if around(j,p)<=1]
   if not near:return
   box=q.choice(near)
  else:box=q.choice(pool)
  pool.remove(box)
  ticket,fuel=[-1,-1] if old else q.sample(pool,2)
  l=dict(x=x,npc=npc,d=1 if npc%7==0 else -1 if npc%7==6 else q.choice([1,-1]),parcel=box,ticket=ticket,fuel=fuel)
  m=q.randrange(4 if old else 16)
  if force in ('key','key_up','key_blocked','far'):m&=~1
  if force in ('cargo_up','cargo'):m&=~2
  if force=='repeated':m|=1
  if r['guard']:
   tg,req,_=r['guard']
   if not m>>req&1:m&=~(1<<tg)
  return l,(p,m,-1,-1,0)
 # Two physically pushable crates, two levers, independently tilable walls.
 # Keep one wall on row 4 as part of the layout split; discard any old held-out geometry.
 gate=q.randrange(7)
 walls=sorted([28+q.choice({'train':[0,2,4,6],'val':[1],'test':[3,5]}[split]),q.randrange(7,28)])
 pool=[i for i in range(35) if i not in [gate,*walls]]
 a,b=q.sample([i for i in pool if 1<=i%7<=5 and 0<i//7<4],2);pool.remove(a)
 if not old:pool.remove(b)
 else:b=-1
 lever=q.choice(pool);pool.remove(lever)
 if old:lb=-1
 else:
  lb=q.choice([i for i in pool if around(i,lever)>=3]);pool.remove(lb)
 c=a if q.random()<.5 else q.choice([i for i in pool if i!=b])
 if c in pool:pool.remove(c)
 d=-1 if old else b if q.random()<.5 else q.choice([i for i in pool if i!=a])
 if d in pool:pool.remove(d)
 pool+=[v for v in (a,b) if v>=0 and v not in (c,d)]
 l=dict(pad=a,padB=b,lever=lever,leverB=lb,gate=gate,walls=walls)
 m=flags(l,c,d,q.randrange(4 if old else 16))
 if r['guard'] and r['guard'][2] and not allowed(r,m,r['guard'][0]):m&=~(1<<r['guard'][0])
 if force in ['lever','leverB']:
  pos=lb if force=='leverB' and lb>=0 else lever
  pool=[j for j in NEIGH[pos] if j in pool]
 if force=='push':
  push=[]
  for j in pool:
   for v in range(4):
    t,_=step(l,r,(j,m,c,d,0),v)
    if (m^t[1])&5:push.append(j)
  pool=push
 if not pool:return
 return l,(q.choice(pool),m,c,d,0)
def statekey(l,r,s):
 u=layout(l);v=rendered(l,r,s)
 if r['game']==F:
  for k,b in [('parcel','cargo'),('ticket','ticket'),('fuel','fuel')]:
   if v[b]:u[k]=True
 return digest([u,v])
def accept(r,s):
 if r['guard']:
  i,j,reset=r['guard']
  if (reset or r['game']==F) and s[1]>>i&1 and not s[1]>>j&1:return False
 return True
def make(q,r,sp,old=False,force=None):
 g=r['game']
 if force is None:
  force=q.choice(['up','up','key','key_up','cargo','cargo_up','','','repeated','far'] if g==F else ['lever','leverB','lever','push','push','',''])
 for _ in range(40):
  pair=form(q,r,sp,old,force)
  if not pair:continue
  l,s=pair
  if not accept(r,s):continue
  if force=='push':
   a=q.choice([i for i in range(4)if (step(l,r,s,i)[0][1]^s[1])&5])
  else:a=0 if force=='up' else 4 if force else q.randrange(6)
  acts=[a]+[q.randrange(6) for _ in range(3)]
  if force in ('key_up','cargo_up','key_blocked'):acts[1]=0
  return l,s,acts
 raise RuntimeError((r,sp,force))
def rec(l,r,s):
 return dict(game=r['game'],code=r['code'],group=r['group'],level=r['level'],ri=r['ri'],rule=r['rule'],layout=digest([r['game'],l]),l=l,s=s,image=statekey(l,r,s),simple=l.get('fuel',l.get('padB'))<0)
def firsts(sp,group,n,seed):
 q=random.Random(seed);seen=set()
 for g in (F,D):
  rr=[r for r in CAT[g] if r['group'] in group]
  for j in range(n):
   r=rr[j%len(rr)]
   for retry in range(200):
    o=r['old_objects'] and q.random()<.40
    l,s,_=make(q,r,sp,o)
    im=statekey(l,r,s)
    if im not in seen:break
   else:raise RuntimeError((g,r,j))
   seen.add(im)
   yield rec(l,r,s)
def understand(sp,group,n,seed,part):
 v=defaultdict(list);rows=[];counts=Counter()
 for i,u in enumerate(firsts(sp,group,n,seed)):
  l=u['l'];s=u['s'];r=R[u['code']];y,z=targets(l,r,s)
  for name,val in dict(y=y,post=z,pre=endstate(l,r,s),gi=G.index(r['game']),ri=r['ri'],ii=i).items():v[name].append(val)
  counts[r['code']]+=1
  rows.append(u)
 path=W/(part+'.jsonl');path.write_text(''.join(json.dumps(u,ensure_ascii=False)+'\n' for u in rows))
 np.savez(S/'data'/(part+'.npz'),**{k:np.array(val,dtype='i' if k in ('ii','ri','gi') else 'int8')for k,val in v.items()})
 print(part,len(rows),len(counts),min(counts.values()),'single',len(rows)*6,'double',np.sum(np.array(v['y'])[:,6:]>=0),flush=True)
def task(t):return understand(*t)
if __name__=='__main__':
 from multiprocessing import Pool
 (S/'data/rules.json').write_text(json.dumps(dict(catalog=CAT,events=classes,states=STATES),indent=1,ensure_ascii=False))
 jobs=[('train','AB',20000,8100,'new'),('val','AB',1520,8200,'dev'),('test','ABC',2880,8300,'blind')]
 with Pool(3)as pool:pool.map(task,jobs)
