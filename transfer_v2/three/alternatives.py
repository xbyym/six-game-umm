"""Evaluation contrast images and training-only loss masks. Shared by both renderers."""
from world import on,D,F
def alternatives(l,r,s,z,a,train):
 goal=on(r,z[1])if r['game']==D else None
 for k,bit in ([('key',0),('cargo',1),('ticket',2),('fuel',3)]if r['game']==F else [('on',1),('onB',3)]):
  if k in ('ticket','fuel')and l['ticket']<0 or k=='onB'and l['leverB']<0:continue
  if train and not ((s[1]^z[1])>>bit&1):continue
  y=z.copy();y[1]^=1<<bit
  yield k,y,goal
 if r['game']==F:
  if a=='up'and s[0]==l['x']and (not train or z[4]):
   y=z.copy();y[4]=1-z[4];y[0]=l['x']-7*y[4]
   yield 'depart',y,None
 else:
  if not train or on(r,s[1])!=goal:yield 'open',z,1-goal
  for k,i in [('crate',2),('crateB',3)]:
   if train and s[i]!=z[i]:
    y=z.copy();y[i]=s[i]
    yield k,y,goal
