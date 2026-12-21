"""Count every top-1 prediction, source image and teacher-forced block in the explicit training stream."""
from commonp import *
from videoio import sha as pixhash
from references import rgb
def rates(p,t):
 return dict(n=len(t),exact=int((p==t).all(1).sum()),first=int((p[:,0]==t[:,0]).sum()),second=int((p[:,1]==t[:,1]).sum()))
def check():
 assert not extra
 info=read(data/'predicted.json')
 assert digest(data/'prediction-trace.jsonl')==info['trace']
 blocks=[r for r in rows(W/'blocks.jsonl')if r['split']=='train']
 trace=rows(data/'prediction-trace.jsonl')
 controls={c['uid']:c for c in rows(W/'manifest.jsonl')if c['split']=='train'}
 active=np.array([[not controls[r['clip']]['states'][k+2*r['block']][-1]for k in (0,1)]for r in blocks])
 assert active.shape==(40000,2)and int(active[:,0].sum())==38254
 assert np.all(active[:,0]|~active[:,1])
 p=np.fromfile(data/'pred.i16','<i2').reshape(40000,2);t=np.fromfile(data/'oracle.i16','<i2').reshape(40000,2)
 assert digest(data/'oracle.i16')==read(data/'checks.json')['oracle'] and digest(data/'pred.i16')==info['pred']
 assert len(blocks)==len(trace)==len(p)==len(t)
 def verify(r):
  path=T/'frames'/r['clip']/(str(8*r['block'])+'.jpg')
  assert digest(path)==r['image']
  return pixhash(rgb(path))
 joint=Counter();pos=Counter();pairs=defaultdict(list);frames={}
 with ThreadPoolExecutor(9)as pool:
  for j,(r,(key,h,x,y),expected)in enumerate(zip(blocks,trace,pool.map(verify,blocks),strict=True)):
   assert r['uid']==key and h==expected
   assert [x,y]==p[j].tolist()and to_int(r['game'],r['events'])==t[j].tolist()
   assert frames.setdefault(r['image'],h)==h
   for i,(g,a)in enumerate(zip(t[j],p[j])):
    assert codes[g][0]==codes[a][0]==r['game']
    joint[i,int(g),int(a)]+=1
    for ev in codes[a][1]or ('none',):pos[i,r['game'],ev]+=1
   for game in ('all',r['game']):
    for block in ('all',r['block']):pairs[game,block].append(j)
 assert len(frames)==info['frames']
 m=[dict(domain=pname,game=g,block=b,**rates(p[v],t[v]))for (g,b),v in pairs.items()]
 assert m[0]['exact']==info['matches']
 tail=[]
 for (g,b),v in pairs.items():
  valid=active[v];hit=p[v]==t[v]
  eligible=valid.any(1);two=valid.all(1)
  tail.append(dict(domain=pname,game=g,block=b,slots=int(valid.sum()),correct_slots=int((hit&valid).sum()),active=int(eligible.sum()),
   active_correct=int(((hit|~valid).all(1)&eligible).sum()),no_padding=int(two.sum()),two_correct=int((hit.all(1)&two).sum())))
 csvsave(report/'training-valid.csv',tail)
 confusion=[dict(domain=pname,position=i+1,truth=a,guess=b,n=c,game=codes[a][0],target='+'.join(codes[a][1])or'none',prediction='+'.join(codes[b][1])or'none')for (i,a,b),c in sorted(joint.items())]
 assert sum(v['n']for v in confusion)==80000
 assert set(pos)=={(i,g,v)for g,v in primitives for i in (0,1)}
 assert len(pos)==26
 hist=[dict(game=g,position=i+1,name=v,n=c)for (i,g,v),c in sorted(pos.items())]
 csvsave(report/'training-events.csv',m);csvsave(report/'training-confusion.csv',confusion);csvsave(report/'training-atoms.csv',hist)
 save(report/'training-events.json',dict(summary=m,valid=tail,confusion=confusion,learned=hist,inputs=digest(data/'predicted.json')),True)
 print('Frozen event source verified',pname,m,len(pos),'active, minimum',min(pos.values()),flush=True)
if __name__=='__main__':check()
