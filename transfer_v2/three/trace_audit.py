"""Can both recorded trajectories be recovered using just RGB and the player's public actions?
Check every first/midpoint and the exact 18 pairs of coordinates, including held-out and transfer runs.
"""
from extension import *
import cv2,hashlib
from references import rgb
from videoio import read,sha
from domain_sweep import location,temp
from stages3d import detect,lattice,proj,plane
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
cache=dest/'routes';cache.mkdir(exist_ok=True,parents=True)
cv2.setNumThreads(1)
def combinations():
 if real:
  return ['finetuned','original','calibrated','interpreter','relit','boards','positions']
 return ['initial','source','boards','positions']
@lru_cache(None)
def manifest(st,phase):
 p=S/st/'manifest.jsonl'if phase in ('position','inventory') else temp(st)/'work/manifest.jsonl'
 return {r['uid']:r for r in rows(p)if r['split']==phase},digest(p)
@lru_cache(None)
def track(game,actions,xy):
 # Recover velocity and project it independently, with no collision response or event branching.
 grid,uv=lattice(game);index=np.linalg.norm(uv-np.array(xy),axis=1).argmin()
 pos=grid[index]
 fractions=(0.,5/32,1/2,27/32,1.)
 result=[proj(pos)/640]
 for code in actions:
  dx=(code=='right')-(code=='left')
  dy=(code=='up')-(code=='down')
  vec=np.array((1.04*dx,(1.13 if game==D else 1.12)*dy,0.))
  for u in fractions[1:]:result.append(proj(pos+vec*u)/640)
  pos=pos+vec
 return np.stack(result).astype('f')
def stage(s,model,phase,strict):
 slot=S/s/('position-'+model)if s=='positions'else S/'boards'/('board-'+model)if s=='boards'else location(s,model)
 images=temp(s)
 ref='three'if s in ('initial','source','original')else 'real'if real else'three'
 templates=base/ref/'data/templates.npz'
 stem=phase+'-005000'
 d=slot.parent/'videos/rgb'/slot.name
 f=d/(stem+'.json')
 if not f.exists():
  assert not strict,f
  return None
 a=load(f);index=f.with_suffix('.jsonl')
 cases,sm=manifest(s,phase)
 assert digest(index)==a['index_sha256']and a['verified_all_frames']
 assert len(cases)==a['count']==(2888 if s=='boards'else 320 if s=='positions'else 2000)
 task=cache/(s+'-'+model+'-'+phase+'.json')
 source=dict(index=a['index_sha256'],templates=digest(templates),manifest=sm,records=a['records_sha256'])
 if task.exists():
  doc=load(task)
  assert doc['sources']==source
  return doc['report']
 if s in ('boards','positions'):assert digest(S/s/'templates.npz')==source['templates']
 check=load(slot/'records'/f.name)
 assert digest(slot/'records'/f.name)==source['records']
 trace={q['uid']:q for q in check['records']}
 bank=dict(np.load(templates))
 inp=rows(index)
 assert len(inp)==len(trace)==len({row['uid']for row in inp}) and trace.keys()==cases.keys()
 def verify(it):
  uid=it['uid'];r=cases[uid]
  movie,meta=read(images/'rgb'/slot.name/stem/(uid+'.zst'))
  assert it==dict(meta,offset=it['offset'],bytes=it['bytes'],video_sha256=it['video_sha256'])
  assert it['events']==trace[uid]['events']and it.get('state_readout')==trace[uid].get('state_readout')
  assert it['mode']=='base'and it['donor'] is None and it['step']==5000
  pic=images/'frames'/uid/'0.jpg'
  x=rgb(pic)
  assert sha(x)==it['condition'][0]and sha(movie[7])==it['condition'][1]
  for j,image in enumerate([x,movie[7]]):
   pred=track(r['game'],tuple(r['actions'][2*j:2*j+2]),tuple(detect(image,r['game'],bank)))
   assert pred.shape==(9,2) and np.array_equal(it['route'][j],pred),(s,model,uid,j,it['route'][j],pred)
  return (uid,r.get('pair'),it['condition'][0],tuple(r['actions'][:2]),sha(np.array(it['route'][0],dtype='f')),it['condition'][1],sha(np.array(it['route'][1],dtype='f')))
 with ThreadPoolExecutor(int(os.getenv('TRACE_WORKERS','7')))as pool:result=list(pool.map(verify,inp))
 pairs=defaultdict(list)
 for z in result:
  if z[1]:pairs[z[1]].append(z)
 for first,second in pairs.values():assert first[2:5]==second[2:5]
 sig=hashlib.sha256(json.dumps(sorted((r[0],r[2],r[3],r[4])for r in result),separators=(',',':')).encode()).hexdigest()
 changed=sum(v[4]!=v[6]for v in result)
 report=dict(stage=s,model=model,phase=phase,clips=len(inp),pairs=len(pairs),first_frame_matches=len(inp),rollout_matches=len(inp),replayed_coordinates=len(inp)*18,templates=ref,first_inputs_sha256=sig,different_second_path=changed)
 dump(task,dict(sources=source,report=report))
 print('Closed loop verified',s,model,phase,len(inp),len(pairs),flush=True)
 return report
def main(strict):
 reports=[];seen={}
 for st in combinations():
  phases=['position']if st=='positions'else ['inventory']if st=='boards'else ['testC','keys']+(['testA','testB']if st in ('initial','finetuned')else[])
  for m in TAGS:
   if m=='3pure'and st=='interpreter':continue
   for phase in phases:
    r=stage(st,m,phase,strict)
    if r:
     reports.append(r)
     assert seen.setdefault((st,phase),r['first_inputs_sha256'])==r['first_inputs_sha256']
   if strict and st=='boards':assert len(reports)>0
 if strict:
  assert sum(t['clips']for t in reports)==(186456 if real else 106456)
  assert len(reports)==(96 if real else 56)
 table('trajectory-audit',reports)
 print('All registered outputs',len(reports),sum(t['clips']for t in reports),sum(t['replayed_coordinates']for t in reports),'waypoints',flush=True)
if __name__=='__main__':main('final'in sys.argv)
