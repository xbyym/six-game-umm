"""Audit what is visible in the actual rasterized images, before running models.
Cross-check all time steps with the renderer-independent simulation and tracked projective geometry.
"""
from make_photo import *
from collections import defaultdict
from stages3d import key_coords,proj,keyloc,plane,hero,sail
from world import on
from math import dist
import itertools
# Predeclared floors in physical pixels of the 640×640 camera, measured by z-buffer ID.
MIN={1:220,2:200,3:32,4:55,5:36,6:52,7:1500,8:850,9:100,10:100,11:140,12:140,13:420,14:420,15:300,16:310,17:18,18:28,19:28}
def expected(g,l):
 if g==F:
  return {1,2,3,4,7,15}|({5,6} if l['ticket']>=0 else set())
 return {1,8,9,11,13,16,17,18}|({10,12,14,19} if l['leverB']>=0 else set())
def endpoints(r,trace,still_image):
 if still_image:yield 0,r['s'],trace['mask']
 else:
  for j,v in enumerate(r['states']):yield j*4,v,trace['frames'][j*4]
def id_check(r,trace,still_image):
 items=expected(r['game'],r['l'])
 assert trace['scene']==style(r['game'],r['l'])
 uid=r.get('uid')or r['image']
 defects=[];maps=[];margins=[];camera=[]
 seen=defaultdict(list)
 for j,v,(hist,sig) in endpoints(r,trace,still_image):
  ix=statekey(r['l'],R[r['code']],v);maps.append((ix,sig))
  assert len(hist)==22 and len(sig)==64 and sum(hist[:20])==640*640
  for k in sorted(items):
   count=hist[k];seen[k].append(count)
   if count<MIN[k]:defects.append((uid,j,ID[k],count,MIN[k]))
  for k in sorted(set(ID)-items):
   if hist[k]:defects.append((uid,j,'unexpected '+ID[k],hist[k],0))
  if r['game']==F:
   p,q=key_coords(r,v)
   # The boarding mat lifts a standing player's feet by 0.056 world units.
   if not v[4]and v[0]==r['l']['x']:
    p=proj(keyloc(r['l'],plane(F,v[0])+[0,0,.056],r['l']['d'],0,True))
   owner=int(v[1]&1)
   pred=hist[-2:];d0=dist(pred,p if owner else q);d1=dist(pred,q if owner else p)
   margins.append(d1-d0);camera.append(d0)
   if d1-d0<=1.0 or d0>12.0:defects.append((uid,j,'key center relative to owner',round(d0,2),round(d1,2)))
 return maps,seen,margins,camera,defects
def load_trace(arg):
 r,b=arg;p=T/'semantics'/(r['image']+'.json')if b else T/'frames'/r['uid']/'objects.json'
 doc=json.loads(p.read_bytes())
 assert len(doc['id_sha256'])==(1 if b else 17)
 assert all(len(h)==64 for h in doc['id_sha256'])
 return doc
def audit(all_tags):
 result={};errors=[];overlap={};best={};partition=defaultdict(set)
 movement=Counter();seen_hash={};repeated=0
 with cf.ThreadPoolExecutor(14) as pool:
  for tag in all_tags:
   ti=time.monotonic();data=read(tag)
   is_u=tag in still
   ids=defaultdict(list);margins=[];proj_err=[];styles=Counter();steps=0;samples=0;bad=0
   for r,trace in zip(data,pool.map(load_trace,((r,is_u)for r in data)),strict=True):
    pairs,seen,margin,x,defects=id_check(r,trace,is_u)
    if defects:bad+=1
    errors.extend(defects);proj_err.extend(x);margins.extend(margin)
    for k,v in seen.items():ids[k].extend(v)
    # Identical public state must give identical RGB including across redundant held-item slots.
    for num,(ix,h) in enumerate(pairs):
     signature=(h,trace['id_sha256'][num*4])
     old=seen_hash.get(ix)
     if old is not None:
      repeated+=1
      if old!=signature:errors.append((r.get('uid',r['image']),-1,'different pixels for same visible state',ix,[old,signature]))
     else:seen_hash[ix]=signature
     partition['train'if tag in ('train','new')else'valid'if tag in ('dev','val')else'test'].add(h)
    if not is_u:
     assert len(trace['frames'])==17
     for j,(h,_)in enumerate(trace['frames']):
      samples+=1
      if j%4:
       movement['instants']+=1
       for k in [1,2,3,4,5,6,7,13,14,18,19]:
        if k in seen:
         movement['relevant_id.'+str(k)]+=1
         if h[k]<MIN[k]:movement['partly_occluded.'+str(k)]+=1
       if h[1]<64:errors.append((r['uid'],j,'actor gone',h[1],64))
    styles[(r['game'],trace['scene'])]+=1;steps+=len(pairs)
   assert len(data)>0
   vis={ID[k]:dict(count=len(vals),minimum=int(min(vals)),p05=float(np.quantile(vals,.05)),median=float(np.median(vals)),floor=MIN[k],failures=sum(y<MIN[k] for y in vals))for k,vals in ids.items()}
   result[tag]=dict(rows=len(data),frames=samples if not is_u else steps,endpoints=steps,per_style={g:[styles[g,j]for j in range(4)]for g in [D,F]},visibility=vis,
     key_center_max=max(proj_err,default=None),minimum_key_gap=min(margins,default=None),bad_rows=bad)
   print(tag,steps,'bad rows',bad,'worst key distance',result[tag]['key_center_max'],'min gap',result[tag]['minimum_key_gap'],'seconds',round(time.monotonic()-ti,1),flush=True)
 overlaps={a+'/'+b:len(partition[a]&partition[b])for a,b in itertools.combinations(partition.keys(),2)}
 a=dict(method='Projected centroids and a separate first subpixel z-buffer ID pass. No model pixels used. Endpoints scored independently from in-between motion.',thresholds=MIN,
     partitions=result,cross=overlaps,unique_public_states=len(seen_hash),same_state_checks=repeated,partial_motion=dict(movement),failures=len(errors))
 save(S/'data/visibility-physical.json',a)
 save(S/'data/visibility-errors.json',errors)
 print('Independent state and color-blind object checks',len(seen_hash),repeated,len(errors),'overlaps',overlaps,flush=True)
 if errors:print('defect summary',Counter(e[2]for e in errors),'examples',errors[:4])
 assert not errors and not any(overlaps.values())
if __name__=='__main__':audit(sys.argv[1:]or tags)
