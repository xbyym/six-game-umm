"""Endpoint state probes, motion and paired rule adherence. Never used inside the model."""
from references import *
from videoio import read,save,folder
from itertools import chain
import math
def mean(x):
 x=[t for t in x if t is not None]
 return float(np.mean(x))if x else None
def hits(xs):
 a=[int(x) for x in xs if x is not None]
 return dict(n=len(a),correct=sum(a),accuracy=sum(a)/len(a)if a else None)
def gradients(im):
 a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
 return np.stack([cv2.Sobel(a,cv2.CV_32F,x,y)[1:-1,1:-1]for x,y in ((1,0),(0,1))])
def motion(gt,pred,xy,route):
 result=[]
 for k,(ref,im)in enumerate(zip(gt,pred),1):
  x,y=np.clip(np.rint(xy[k]).astype(int),[12,26],[308,317])
  patch=ref[y-26:y+3,x-12:x+12]
  generated=im[y-26:y+3,x-12:x+12]
  move=np.linalg.norm(xy[k]-xy[k-1])>2
  error=mae=edge=None
  if np.linalg.norm(xy[k]-xy[0])>6:
   _,_,(px,py),_=cv2.minMaxLoc(cv2.matchTemplate(im,patch,cv2.TM_SQDIFF))
   error=float(np.hypot(px+12-x,py+26-y))
  if move:
   a,b=map(gradients,[patch,generated])
   edge=float((a*b).sum()/max(1e-6,np.linalg.norm(a)*np.linalg.norm(b)))
   mae=float(cv2.absdiff(patch,generated).mean())
  result.append([mae,edge,error,float(cv2.absdiff(ref,im).mean())])
 err=float(np.linalg.norm(np.array(route)[1,0]*320-xy[8])) if route is not None else None
 return result,err
def margin(a,b,y):
 err=float(np.abs(a-y).mean());sep=float(np.abs(a-b).mean())
 return float((np.abs(b-y).mean()-err)/sep),err/sep,err
def probes(r,arr,y):
 out=[];cases=json.loads(arr['cases'].item())
 if not cases:return out
 ix=arr['pix'];ref=arr['ref'];alt=arr['alt'];side=arr['side']
 for t in cases:
  j=t['j'];l=t.pop('a');h=t.pop('b');n=h-l
  if n<48:continue
  idx=slice(l,h)
  a=ref[idx].astype('i2');b=alt[idx].astype('i2');z=y[4*j+3].reshape(-1,3)[ix[idx]].astype('i2')
  strength,err,mae=margin(a,b,z)
  t.update(n=n,margin=strength,err=err,mae=mae,ok=strength>=.25,strict=strength>=.25 and err<=.45)
  if t['name']=='key' and not r.get('legacy'):
   for name,k in [('player',1),('npc',2)]:
    take=side[idx]==k
    t[name]=margin(a[take],b[take],z[take])[0]if take.sum()>=12 else None
   t['ownership']=None if t['player']is None or t['npc']is None else min(t['player'],t['npc'])>=.25
  out.append(t)
 return out
def valid_actions(r):
 # Legacy special samples store dictionary states and a count of padded tail actions.
 # Preserve the terminal event. Only the subsequent padding is ignored.
 if r.get('legacy'):
  mask=[i<4-r.get('terminal',0) for i in range(4)]
  if 'states'in r:
   assert mask==[not (z.get('won',False)or z.get('lost',False)) for z in r['states'][:4]]
  return mask
 return [not bool(z[-1]) for z in r['states'][:4]]
def clip(r,d):
 y,m=read(d/(r['uid']+'.zst'))
 assert m['uid']==r['uid']
 gen=np.stack([small(t)for t in y])
 with np.load(C/(r['uid']+'.npz'))as a:
  assert a['first'].item()==m['condition'][0]
  probe=probes(r,a,y)
  details,err=motion(a['gt'],gen,a['coords'],m['route'])
 usable=valid_actions(r)
 under=None if m['events']is None else [bool(set(t)==set(p))if valid else None for t,p,valid in zip(r['events'],m['events'],usable,strict=True)]
 rec={k:r.get(k)for k in ('uid','game','group','code','level','layout','kind','pair')}
 if m.get('state_readout')is not None:
  assert np.shape(m['state_readout'])==(4,9)
  rec['state_readout']=m['state_readout']
 rec.update(frames=details,probes=probe,events=m['events'],donor=m['donor'],under=under,handover=err)
 return gen,rec
def compare(a,b,x,y,images):
 u=a['uid'];v=b['uid']
 with np.load(C/(u+'~'+v+'.npz'))as p:
  idx=p['idx'];ar=p['ga'].astype('i2');br=p['gb'].astype('i2')
 if len(idx)<64:return None
 ag=images[u].reshape(-1,3)[idx].astype('i2');bg=images[v].reshape(-1,3)[idx].astype('i2')
 sa,ea,_=margin(ar,br,ag);sb,eb,_=margin(br,ar,bg)
 rev=max(margin(br,ar,ag)[1],margin(ar,br,bg)[1])
 strength=min(sa,sb);err=max(ea,eb)
 first=next(j for j,(p,q)in enumerate(zip(a['events'],b['events']))if set(p)!=set(q))
 pred=None
 if x['under']is not None:pred=bool(x['under'][first] and y['under'][first])
 return dict(a=u,b=v,pair=a.get('pair'),game=a['game'],layout=a.get('layout')or u,kind=a.get('kind'),group=a.get('group'),levels=[a.get('level'),b.get('level')],first=first,under=pred,n=len(idx),strength=strength,err=err,ok=strength>0,strong=strength>=.25 and err<=.45,flipped=max(sa,sb)<=-.25 and rev<=.45,margin_a=sa,margin_b=sb)
def segment(records,i,j):
 frames=[f for x in records for f in x['frames'][i:j]]
 def col(k):return [f[k]for f in frames if f[k]is not None]
 loc=col(2)
 pred=[all(t for t in r['under'][i//4:j//4]if t is not None)for r in records if r['under'] is not None and any(t is not None for t in r['under'][i//4:j//4])]
 return dict(motion_n=len(col(0)),mae=mean(col(0)),edge=mean(col(1)),location_n=len(loc),hits=sum(v<=8 for v in loc),hit=mean(v<=8 for v in loc),full=mean(col(3)),under=hits(pred))
def rate_by_change(items):
 a,b=[hits(x['ok']for x in items if x['changed']==k) for k in (True,False)]
 return dict(positive=a,negative=b,balanced=mean([a['accuracy'],b['accuracy']]))
def pair_stats(ps):
 return dict(pairs=len(ps),strong=sum(t['strong']for t in ps),strong_rate=mean(t['strong']for t in ps),both=sum(t['ok']for t in ps),both_rate=mean(t['ok']for t in ps),flip=hits(t['flipped']for t in ps),event_both=hits(t['under']for t in ps),given_event_correct=hits(t['strong']for t in ps if t['under']),given_event_error=hits(t['strong']for t in ps if t['under']is False))
def key_scores(records):
 detail=[]
 for rec in records:
  if rec['kind'] not in ('pickup','far','repeated'):continue
  probes=[p for p in rec['probes'] if p['name']=='key']
  if not probes or probes[0]['j']!=0:continue
  p=probes[0];others=probes[1:]
  row=dict(uid=rec['uid'],kind=rec['kind'],step1=p['ok'],both=p['ownership'],player=p['player']>=.25 if p['player']is not None else None,npc=p['npc']>=.25 if p['npc']is not None else None,under=rec['under'][0]if rec['under']is not None else None,held_n=len(others))
  if row['kind']=='pickup':
   assert p['state']and p['changed']and all(t['state']for t in others)
   row.update(series=[p['ownership']for p in probes],all_held=all(p['ok']for p in probes),all_ownership=all(p['ownership']for p in probes)if all(p['ownership']is not None for p in probes)else None,held_post=all(t['ok']for t in others)if others else None)
  detail.append(row)
 if not detail:return {}
 res={}
 for label in ('pickup','far','repeated'):
  v=[x for x in detail if x['kind']==label]
  res[label]={k:hits(x.get(k)for x in v)for k in ('step1','both','player','npc','under')}
  if label=='pickup':
   res[label].update({k:hits(x.get(k)for x in v) for k in ('all_held','all_ownership','held_post')})
   res[label]['conditional_on_pickup']=hits(x.get('held_post')for x in v if x['step1'])
   res[label]['by_step']=[hits(x['series'][k]for x in v if len(x['series'])>k)for k in range(4)]
   res[label]['through_four']=hits(x['all_ownership']for x in v if len(x['series'])==4)
 return res
def summarize(records,pairs):
 result=dict(n=len(records),**pair_stats(pairs),all=segment(records,0,16),first=segment(records,0,8),second=segment(records,8,16),handover=mean(x['handover']for x in records))
 result['by_objects']={k:pair_stats([x for x in pairs if x['kind']==k])for k in ('old_objects','full')}
 result['by_first']={k:pair_stats([x for x in pairs if x['first']==k])for k in range(4)}
 result['by_group']={k:pair_stats([x for x in pairs if x['group']==k])for k in 'ABC'if any(x['group']==k for x in pairs)}
 probes=[p for r in records for p in r['probes']]
 legacy=all(x['kind']is None for x in records)
 def main(x):return not x['natural']or x['changed']or x.get('interact',False)or legacy
 items=[x for x in probes if main(x)]
 result['rule']=rate_by_change([x for x in items if not x['natural']])
 result['natural']=rate_by_change([x for x in items if x['natural']])
 result['details']={k:rate_by_change([x for x in items if x['name']==k])for k in sorted({x['name']for x in items})}
 result['state']={k:dict(positive=hits(x['ok']for x in probes if x['name']==k and x.get('state')),negative=hits(x['ok']for x in probes if x['name']==k and x.get('state')is False))for k in sorted({x['name']for x in probes if 'state'in x})}
 chains=[]
 for r in records:
  v=[p for p in r['probes']if main(p)]
  if any(p['changed']and not p['natural'] and p['j']>0 for p in v)and len(set(p['j']for p in v))>=2:chains.append(all(p['ok']for p in v))
 result['chain']=hits(chains);result['keys']=key_scores(records)
 return result
def run(tag):
 root=Path(os.environ['GCACHE']);d=folder()/tag;info=json.load(open(d/'complete.json'));rows=choose(load_manifest(),info['phase'])
 mapping={r['uid']:r for r in rows}
 assert len(rows)==info['clips']==len(mapping)
 pairs=pairs0(rows);covered=set();groups=[]
 for a,b in pairs:
  groups.append((a,b));covered.update((a['uid'],b['uid']))
 groups+=[(r,)for r in rows if r['uid']not in covered]
 def work(group):
  images={};records=[]
  for r in group:
   img,rec=clip(r,d);images[r['uid']]=img;records.append(rec)
  p=compare(*group,*records,images)if len(group)==2 else None
  return records,p
 start=time.time();recs={};ps=[]
 with ThreadPoolExecutor(int(os.getenv('SCORE_THREADS','10')))as pool:
  for j,(rr,p)in enumerate(pool.map(work,groups)):
   for r in rr:recs[r['uid']]=r
   if p:ps.append(p)
   if j%100==0:print(tag,j,len(groups),round(time.time()-start,1),flush=True)
 records=[recs[r['uid']]for r in rows]
 games=sorted({r['game']for r in records})
 out=dict(**info,eligible=len(ps),candidates=len(pairs),overall=summarize(records,ps),games={g:summarize([r for r in records if r['game']==g],[p for p in ps if p['game']==g])for g in games})
 for key,data in [('records',dict(records=records,pairs=ps)),('metrics',out)]:
  (root/key).mkdir(exist_ok=True,parents=True);save(data,root/key/(tag+'.json'))
 print(tag,'strong',out['overall']['strong'],len(ps),'hit',out['overall']['all']['hit'],'keys',out['overall']['keys'].get('pickup',{}).get('step1'),'done',flush=True)
 if os.environ.get('REVIEW_EACH')=='1' and info['phase']=='fast':
  from review import validation_movie
  validation_movie(root.name,info['step'])
 return out
if __name__=='__main__':run(sys.argv[1])
