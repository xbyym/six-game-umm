"""Finite, deterministic rule engine shared by 2D & 3D. Rules are data, never executable user text."""
import json, os, itertools as it, random, hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
X=Path(__file__).resolve().parent
V=json.loads((X/'vocabulary.json').read_text())
A=list(V['actions']); G=list(V['games'])
D,F='dock','ferry_npc'
NAMES={F:['钥匙','货箱','船票','燃料'],D:['踏板A','拉杆A','踏板B','拉杆B']}
EVENTS=['key','parcel','ticket','fuel']
OLD=[(g,r)for g in G for r in V['rules'][g]]
classes={F:[[],['key'],['parcel'],['key','parcel'],['depart']],D:[[],['gate_open'],['gate_closed'],['lever_down'],['lever_reset'],['lever_down','gate_open'],['lever_reset','gate_closed']],'iris_dual':[[],['turn_left'],['turn_right'],['caught'],['open'],['clear'],['turn_left','caught'],['turn_right','caught']],'ruins':[[],['gold'],['violet']]}
for e in [[t for i,t in enumerate(EVENTS) if (k>>i)&1] for k in range(16)]:
 if e not in classes[F]:classes[F].append(e)
for le,gate in it.product(['lever_down','lever_reset','leverB_down','leverB_reset'],['','gate_open','gate_closed']):
 e=[le]+([gate] if gate else [])
 if e not in classes[D]:classes[D].append(e)
NC=max(map(len,classes.values()))
STATES={F:['钥匙归玩家','货箱归玩家','持有船票','持有燃料','玩家普通格','玩家在跳板','玩家在船上','船已离岸','满足开船条件'],D:['踏板A受压','拉杆A扳下','踏板B受压','拉杆B扳下','拉杆A解锁','拉杆B解锁','门开','允许通行','已通关']}
NS=9
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]
def table(fn):return sum(int(bool(fn(i)))<<i for i in range(16))
bits=[table(lambda m:m&(1<<j)) for j in range(4)]
def compile_rules(g):
 rng=random.Random(439 if g==F else 341)
 names=NAMES[g];old=V['rules'][g];base='开船条件 = ' if g==F else '开门条件 = '
 atom=[('持有'+n if g==F else n+('已压下' if j%2==0 else '已扳下')) for j,n in enumerate(names)]
 def inv(i):return atom[i].replace('持有','未持有') if g==F else atom[i].replace('已','未')
 catalog={}; out=[]
 def add(t,text,depth,guard=None,legacy=False):
  # guard stores target bit, required bit, auto reset
  guard=tuple(guard or ())
  if not legacy:text=base+text
  if guard and not legacy:
   a,b,reset=guard
   text+='\n'+inv(b)+' → 禁止'+('领取'+names[a] if g==F else '操作'+names[a])
   if reset:text+='，'+names[a]+'自动复位'
  if (t,guard) in catalog or not t:return
  # Discard redundant/unsatisfiable predicates after restricting to attainable masks.
  target=guard[0] if guard else -1
  need=guard[1] if guard else -1
  feasible=[m for m in range(16) if not guard or (g==D and not guard[2]) or not (m>>target&1) or (m>>need&1)]
  valid=sum(1<<i for i in feasible)
  sig=(t & valid,guard)
  if not sig[0] or (not legacy and sig[0]==valid) or any(v['sig']==sig for v in catalog.values()):return
  orig=all(((t>>i)&1)==((t>>(i%4))&1) for i in range(16)) and (not guard or max(guard[:2])<2)
  r=dict(game=g,rule=text,level=depth,table=t,guard=guard,old_objects=orig,legacy=legacy,sig=sig)
  catalog[t,guard]=r
  if legacy:out.append(r)
 a,b,c,d=bits
 tt=([65535,a,b,a&b] if g==F else [a,b,a&b,a&b,a|b])
 for i,t in enumerate(tt):add(t,old[i],5 if g==D and i==3 else 2 if i>=2 and (g==D or i>2) else 1, (1,0,1) if (g==D and i==3) else None,True)
 for j in range(4):
  add(bits[j],atom[j],1)
  add(65535^bits[j],inv(j),3)
 for i,j in it.combinations(range(4),2):
  x,y=bits[i],bits[j]
  add(x&y,atom[i]+' 且 '+atom[j],2);add(x|y,atom[i]+' 或 '+atom[j],2)
  add(65535^(x^y),atom[i]+' 与 '+atom[j]+' 同真或同假',3)
  add(x^y,atom[i]+' 与 '+atom[j]+' 恰好一项成立',3)
  add(x&~y,atom[i]+' 且 '+inv(j),3);add(y&~x,atom[j]+' 且 '+inv(i),3)
  add(65535^(x|y),inv(i)+' 且 '+inv(j),3)
  add(65535^(x&y),inv(i)+' 或 '+inv(j),3)
  add(x|(~y&65535),atom[i]+' 或 '+inv(j),3);add(y|(~x&65535),atom[j]+' 或 '+inv(i),3)
 for i,j,k in it.permutations(range(4),3):
  x,y,z=bits[i],bits[j],bits[k]
  add(x&(y|z),atom[i]+' 且（'+atom[j]+' 或 '+atom[k]+'）',4)
  add(x|(y&z),atom[i]+' 或（'+atom[j]+' 且 '+atom[k]+'）',4)
  add(x&(y|~z),atom[i]+' 且（'+atom[j]+' 或 '+inv(k)+'）',4)
  add(x&y&z,atom[i]+' 且 '+atom[j]+' 且 '+atom[k],4)
 for target,req in ([(0,1),(0,2),(0,3),(1,0),(2,0),(3,1)] if g==F else [(1,0),(3,0),(1,2),(3,2)]):
  for reset in ([0]if g==F else [0,1]):
   for i in range(4):
    if i==target:continue
    guard=(target,req,reset)
    add(bits[target]&bits[i],atom[target]+' 且 '+atom[i],5,guard)
    add(bits[target]|bits[i],atom[target]+' 或 '+atom[i],5,guard)
    add(bits[target],atom[target],5,guard)
 # Old-only OOD composites have never been used by any 5K parent.
 fixed={r['rule'] for r in out};chosen={k:[] for k in 'ABC'};chosen['A'].extend(out)
 def select(what,k,quota):
  pool=[r for r in catalog.values()if r['rule'] not in fixed and what(r)]
  rng.shuffle(pool)
  assert len(pool)>=quota,(g,k,quota,len(pool))
  chosen[k].extend(pool[:quota]);fixed.update(r['rule'] for r in pool[:quota])
 for k in 'BC':
  select(lambda r:r['old_objects'] and r['level'] in [2,3] and len(r['rule'].split(' = ')[-1])>7,k,4)
 for k in 'BC':
  for depth,n in [(2,2),(3,4),(4,6),(5,4)]:select(lambda r:r['level']==depth and not r['old_objects'],k,n)
 for depth,n in [(1,2),(2,6),(3,14),(4,15)]:select(lambda r:r['level']==depth,'A',n)
 select(lambda r:r['level']==5,'A',56-len(chosen['A']))
 for k,rs in chosen.items():
  for i,r in enumerate(rs):
   r.update(group=k,number=i,code=g+'-'+k+str(i).zfill(2))
   r.pop('sig')
 return sum(chosen.values(),[])
CAT={g:compile_rules(g)for g in [D,F]}
R={r['code']:r for rows in CAT.values() for r in rows}
rules=OLD+[(r['game'],r['rule']) for r in R.values() if not r['legacy']]
INDEX={k:i for i,k in enumerate(rules)}
for r in R.values():r['ri']=INDEX[r['game'],r['rule']]
assert len(rules)==len(INDEX)==196
def on(r,m):return (r['table']>>m)&1
def allowed(r,m,i):
 guard=r['guard']
 return int(not guard or guard[0]!=i or m>>guard[1]&1)
def cell(p):return [p%7,p//7]
def coord(p):return p[0]+7*p[1]
def around(p,q):return abs(p%7-q%7)+abs(p//7-q//7)
NEIGH={p:[q for q in range(35)if around(p,q)==1] for p in range(35)}
def move(p,a):
 q=p+[-7,7,-1,1,0,0][a]
 return q if q in NEIGH[p] else p
def flags(l,c,d,m):
 return (m&10)|int(l['pad'] in (c,d))|int(d>=0 and l['padB'] in (c,d))*4
def endstate(l,r,s):
 p,m,c,d,w=s
 bits=[m>>i&1 for i in range(4)]
 if r['game']==F:
  return bits+[int(not w and p!=l['x']),int(not w and p==l['x']),w,w,on(r,m)]
 return bits+[allowed(r,m,1),allowed(r,m,3) if d>=0 else -100,on(r,m),int(on(r,m) and p in NEIGH[l['gate']]),w]
def step(l,r,s,a):
 p,m,c,d,w=s
 if w:return s,[]
 g=r['game'];e=[];q=move(p,a)
 if g==F:
  if a==4:
   for i,loc in enumerate([l['npc'],l['parcel'],l['ticket'],l['fuel']]):
    if loc>=0 and not m>>i&1 and around(p,loc)<=1 and allowed(r,s[1],i):
     m|=1<<i;e.append(EVENTS[i])
  elif a==0 and p==l['x'] and on(r,m):
   w=1;e=['depart'];p=l['x']-7
  elif 0<=q<21 and q!=l['npc']:p=q
 else:
  def clear(x):return 0<=x<35 and x not in l['walls'] and x not in (l['lever'],l['leverB'])
  if a==4:
   for i,z in [(1,l['lever']),(3,l['leverB'])]:
    if z>=0 and p in NEIGH[z]:
     if allowed(r,m,i):m^=1<<i
     break
  elif a<4 and clear(q) and (q!=l['gate'] or on(r,m)):
   if q in (c,d):
    z=move(q,a)
    if clear(z) and z not in (c,d,l['gate']):
     if q==c:c=z
     else:d=z
     p=q
   else:p=q
  m=flags(l,c,d,m)
  if r['guard'] and r['guard'][2]:
   i=r['guard'][0]
   if not allowed(r,m,i):m&=~(1<<i)
  for i,key in [(1,'lever'),(3,'leverB')]:
   if (s[1]^m)>>i&1:e.append(key+('_down' if m>>i&1 else '_reset'))
  if on(r,m)!=on(r,s[1]):e.append('gate_open' if on(r,m)else 'gate_closed')
  w=int(p==l['gate'] and on(r,m))
 return (p,m,c,d,w),e
def rendered(l,r,s):
 p,m,c,d,w=s
 if r['game']==F:
  return dict(p=cell(p),key=bool(m&1),cargo=bool(m&2),ticket=bool(m&4),fuel=bool(m&8),aboard=bool(w),won=bool(w))
 return dict(p=cell(p),crate=cell(c),crateB=cell(d)if d>=0 else None,on=bool(m&2),onB=bool(m&8),open=bool(on(r,m)),pressed=bool(m&1),pressedB=bool(m&4),won=bool(w))
def layout(l):
 return {k:(v if k in ['x','d']else [cell(c) for c in v]if k=='walls' else cell(v) if v>=0 else None)for k,v in l.items()}
def seq(l,r,s,acts):
 states=[s];ev=[]
 for a in acts:
  s,e=step(l,r,s,a);states.append(s);ev.append(e)
 return states,ev
def targets(l,r,s):
 states=[step(l,r,s,a)for a in range(6)]
 states.extend(step(l,r,states[a][0],b) if not states[a][0][-1] else (None,None) for a in range(6) for b in range(6))
 y=[];z=[];cl=classes[r['game']]
 for t,e in states:
  y.append(-100 if t is None else cl.index(e))
  z.append([-100]*NS if t is None else endstate(l,r,t))
 return y,z
if __name__=='__main__':
 for g,rs in CAT.items():
  print(g,Counter((r['group'],r['level'])for r in rs),len(classes[g]))
  assert len(rs)==96
  for k in 'ABC':print(k,[r['rule'] for r in rs if r['group']==k and r['old_objects']])
