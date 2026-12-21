"""Create counterfactuals only for evaluating the 100 examples. This directory never supplies loss maps."""
from build import Scene,alternatives,jpeg,T,S,W,R,mp
from videoio import choose
import json,atexit

def init():
 global sc
 sc=Scene();atexit.register(sc.close)
def counterfactual(row):
 l=row['l'];r=R[row['code']];n=0
 d=T/'tiny_probes'/row['uid'];d.mkdir(parents=True,exist_ok=True)
 for j,(s,z)in enumerate(zip(row['states'],row['states'][1:])):
  if s[-1]:break
  for name,y,override in alternatives(l,r,s,z,row['actions'][j],False):
   sc.gate_override=override
   p=d/(str(j)+name+'.jpg')
   if not p.exists():p.write_bytes(jpeg(sc.draw(l,r,y,y,1.)))
   n+=1
 return n
if __name__=='__main__':
 rows=choose(list(map(json.loads,open(W/'train.jsonl'))),'tiny')
 assert len(rows)==100
 with mp.get_context('fork').Pool(8,initializer=init)as workers:
  ns=workers.map(counterfactual,rows)
 print(len(rows),'tiny IDs',sum(ns),'counterfactuals')
