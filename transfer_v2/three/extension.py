"""Recount both backbones and all token views from raw predictions, independently of the first 3D report.
Supports a separate matched PBR transfer tree. Primary evaluations never substitute held-out groups for validation.
"""
import os,sys
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reporting'))
from understanding import S,T,W,load,rows,writecsv,dump,read_task
from verify_runs import digest,audit_phase
from contrast import matched,units
from collections import Counter,defaultdict
import json,numpy as np
from world import F,D,R
base=Path(os.environ['SAVE2']);real=os.getenv('REAL_STAGE')=='1'
assert S==base/('real' if real else 'three')
dest=S/'extra'/'report';dest.mkdir(parents=True,exist_ok=True)
out=Path(os.environ['DL'])/('extension' if real else '3d-extension')
out.mkdir(exist_ok=True,parents=True)
TAGS=['3pure','3ev','3e','3pev','3pe','3qev','3qe']
TINY=dict(zip(TAGS,['tiny0','tiny1','tinyE','tinyP','tinyPE','tinyQ','tinyQE']))
SHORT={v:k for k,v in TINY.items()}
channels={'3pure':('none','direct_text',False,0),'3ev':('us','ev',True,529),'3e':('us','e',True,0),
          '3pev':('us','ev',False,529),'3pe':('us','e',False,0),'3qev':('qs','ev',False,400),'3qe':('qs','e',False,0)}
compare=[('3e','3ev'),('3qe','3qev'),('3pe','3pev'),('3qev','3pev'),('3qe','3pe'),('3ev','3pev'),('3e','3pe'),
         ('3qev','3ev'),('3qe','3e')]+[(k,'3pure')for k in TAGS[1:]]
def primary(tag):return SHORT.get(tag,tag)
def folder(name,root=S):
 return root/name if primary(name)in {'3pure','3ev','vae'}else root/'extra'/name
def table(k,li):
 if not li:return
 dump(dest/(k+'.json'),li)
 for root in [out,dest]:writecsv(root/(k+'.csv'),li)
def under():
 bundles=[]
 for k in ['us','qs']:
  if not (S/k/'done.json').exists():continue
  m=load(S/k/'done.json');assert m['updates']==m['selected']==500
  sets=read_task(k);bundles.append(sets)
  print('Understanding',k,[(r['group'],r['game'],r['steps'],round(100*r['balanced'],3),r['correct'],r['n'])for r in sets[1]if r['group']=='C'],flush=True)
  for stage in (0,500):
   it=[t for t in sets[0]if t['step']==stage and t['dataset']=='AB']
   print(k,stage,'minimum AB',min(t['balanced']for t in it))
 for k,sets in zip(['validation','scores','by-rule','states','cases'],zip(*bundles)):table('under-'+k,sum(sets,[]))
def completed(tag):
 return (folder(tag)/'finished.json').is_file()
def audit(tag):
 only=primary(tag);tiny=only!=tag;d=folder(tag);src=base/'three/extra/design.json'
 branch,view,native,visual=channels[only]
 des=load(src);parent=des['branches'][only][0]
 it=load(d/'finished.json');cfg=load(d/'config.json')
 assert it['step']==it['updates']==cfg['steps']==cfg['additional_updates']==(500 if tiny else 5000)
 assert (cfg['tokens'],cfg['resolution'],cfg['patch'],cfg['frames'],cfg['fps'])==({'first':100,'route':10,'future':200,'total':310},640,4,17,4)
 assert cfg['training_start']==0 and cfg['seed']==15011 and cfg['closed_loop']and cfg['teacher_forcing']
 assert not cfg['external_state_input']and not cfg['external_event_input']and not cfg['generator_state_loss']
 assert cfg['view']==view and cfg['native_kv']==native and (cfg.get('understanding_branch')or'none')==branch
 assert cfg['auxiliary_state_loss_in_understanding']==(branch!='none')
 if cfg.get('frozen_visual_positions')is not None:
  assert cfg['frozen_visual_positions']==visual and cfg['frozen_event_positions']==(0 if branch=='none'else 2)
 assert cfg['global_batch']==cfg['accum']*cfg['micro']*6==cfg['global_clips']*2==192
 samp=load(S/'data'/('sampler-tiny.json'if tiny else'sampler-full.json'))
 assert samp['sha256']==cfg['index_sha256'] and samp['manifest']==cfg['source']==digest(W/'manifest.jsonl')
 assert samp['unique_clips']==cfg['fresh']==(100 if tiny else 20000) and cfg['blocks']==cfg['fresh']*2 and cfg['replay']==0
 if real:
  initial=folder(only,base/'three')/'step-005000.pt'
  assert cfg['parent_step']==5000
 else:
  initial=base/parent/'step-010000.pt'
  assert cfg['parent_step']==10000
 assert str(initial)==cfg['init']
 names=[f'fast-{step:06}'for step in range(500 if tiny else 0,it['step']+1,500)]
 names+=['tiny-000500']if tiny else [k+'-005000'for k in ('val','testA','testB','testC','keys')]
 checks=[]
 for phase in names:
  path=d/'metrics'/(phase+'.json');meta=dest/'checked'/(tag+'-'+phase+'.json')
  if not meta.exists():dump(meta,audit_phase(tag,path))
  c=load(meta);assert c['metrics_sha256']==digest(path)and c['records_sha256']==digest(d/'records'/path.name)
  checks.append(c)
  if c['step']and c['phase']=='fast':
   step=c['step']
   assert (d/f'step-{step:06}.pt').stat().st_size>cfg['parameters']*2
   assert (S/'videos/by-step'/tag/f'{step:06}.mp4').stat().st_size>4096
 print('Checked',tag,'steps',it['step'],'phases',len(checks),'clips',sum(x['clips']for x in checks),flush=True)
 return checks
@lru_cache(None)
def distinct():
 rr=load(base/'three/report/novel-pairs.json')
 assert sum(z['eligible']and z['group']=='C'for z in rr)==425
 for p in ['B','C']:
  src=rows(W/('test'+p+'.jsonl'));ii={r['uid']:r for r in src}
  for r in rr:
   if r['group']!=p:continue
   assert [ii[r[k]]['code']for k in ('a','b')]==[r['code_a'],r['code_b']]
 return {r['pair']for r in rr if r['eligible']}
def avg(xs):
 ok=[float(v)for v in xs if v is not None]
 return sum(ok)/len(ok)if ok else None
def hits(r,cols):
 out={}
 for a,b in cols:
  x=[int(t[b])for t in r if t[b]is not None]
  out[a]=sum(x);out[a+'_n']=len(x);out[a+'_rate']=sum(x)/len(x)if x else None
 return out
fields=[('strict','strong'),('closer','ok'),('reversed','flipped'),('event','under')]
keyfields=[('pickup','pickup'),('ownership','ownership'),('persistence','persistence'),('far','far'),('repeated','repeated')]
def perf(tag,phase,root=None,step=5000):
 path=(folder(tag)if root is None else root)/'records'/f'{phase}-{step:06}.json'
 x=units(path)
 if phase=='keys':assert len(x)==2000
 if phase.startswith('test'):assert len(x)==1000
 return x
def slices(tab,phase):
 yield 'all',tab
 if phase=='keys':return
 for g in (F,D):
  sub={k:v for k,v in tab.items()if v['game']==g}
  if sub:yield g,sub
 if phase in ('testB','testC'):
  subset={k:v for k,v in tab.items()if k in distinct()}
  yield 'distinct',subset
  for g in (F,D):
   s={k:v for k,v in subset.items()if v['game']==g}
   if s:yield 'distinct-'+g,s
 if phase.startswith('test'):
  for name,cond in [('early',lambda x:x['first']<2),('late',lambda x:x['first']>=2),('simple',lambda x:x['kind']=='old_objects'),('complex',lambda x:x['kind']=='full')]:
   sel={k:v for k,v in tab.items()if cond(v)}
   if sel:yield name,sel
def byview(avail,extra,rep=4000):
 scores=[];contrasts=[];keys=[];loss=[];steps=[];local=[];ledger=[];objects=[]
 tags=[t for t in TAGS if t in avail]
 for a in avail:
  d=folder(a);tiny=a in SHORT;cfg=load(d/'config.json')
  for z in sorted((d/'metrics').glob('fast-*.json')):
   m=load(z)
   if m['step']>cfg['steps']:continue
   for domain,v in dict(all=m['overall'],**m['games']).items():
    steps.append(dict(model=a,game=domain,step=m['step'],pairs=v['pairs'],strict=v['strong'],accuracy=v['strong_rate'],location=v['all']['hit'],motion=v['all']['mae'],edge=v['all']['edge']))
  for ph in (['tiny']if tiny else ['val','testA','testB','testC','keys']):
   m=load(d/'metrics'/f'{ph}-{cfg["steps"]:06}.json')
   for g,mm in dict(all=m['overall'],**m['games']).items():
    for k,item in mm['details'].items():
     for group in ('positive','negative'):
      z=item.get(group)
      if z:local.append(dict(model=a,phase=ph,game=g,field=k,condition=group,**z))
    for scope in ['all','first','second']:
     q=mm[scope];loss.append(dict(model=a,phase=ph,game=g,block=scope,n=q['location_n'],hits=q['hits'],location=q['hit'],motion_n=q['motion_n'],mae=q['mae'],edge=q['edge'],full=q['full'],events_correct=q['under']['correct'],events_n=q['under']['n']))
   if ph=='keys':
    for k,q in m['overall']['keys'].items():
     for field,value in q.items():
      if field=='by_step':
       for j,h in enumerate(value):keys.append(dict(model=a,kind=k,metric='ownership'+str(j+1),**h))
      else:keys.append(dict(model=a,kind=k,metric=field,**value))
   if ph.startswith('test'):
    rec=load(d/'records'/f'{ph}-005000.json')
    for rr in rec['records']:
     for z in rr['probes']:
      if not z['changed']:continue
      objects.append(dict(model=a,phase=ph,game=rr['game'],field=z['name'],uid=rr['uid'],action=z['j']+1,correct=z['ok'],strict=z['strict'],both=z.get('ownership')))
   tab=perf(a,ph,step=cfg['steps'])
   for name,u in slices(tab,ph):
    if not u:continue
    col=keyfields if ph=='keys'else fields
    z=dict(model=a,phase=ph,scope=name,**hits(u.values(),col))
    if ph!='keys':
     if name=='all':assert z['strict']==m['overall']['strong']
     for event in (True,False):
      ok=[q['strong']for q in u.values()if q['under']is event]
      key='if_correct'if event else'if_wrong'
      z[key]=sum(ok);z[key+'_n']=len(ok)
    else:
     q=m['overall']['keys']['pickup']
     for v,k in [('pickup','step1'),('ownership','both'),('persistence','through_four')]:
      assert z[v]==q[k]['correct']and z[v+'_n']==q[k]['n']
    scores.append(z)
    if name=='all':
     ledger.extend(dict(model=a,phase=ph,item=k,**q)for k,q in u.items())
  status=[z['strict']for z in scores if z['model']==a and z['scope']=='all'and z['phase'].startswith('test')]
  print(a,'A B C',status,flush=True)
 for ph in ['testA','testB','testC','keys']:
  cl=keyfields if ph=='keys'else fields[:1]
  sample={k:dict(slices(perf(k,ph),ph))for k in tags}
  for a,b in compare:
   if not(a in tags and b in tags):continue
   for scope in ['all',D,F,'distinct','distinct-'+D,'distinct-'+F]:
    if scope not in sample[a]:continue
    for m in matched(sample[a][scope],sample[b][scope],cl,rep):
     contrasts.append(dict(phase=ph,scope=scope,model=a,baseline=b,**m))
 table('training-curve',steps);table('held-out',scores);table('motion',loss);table('keys',keys)
 table('events',local);table('contrasts',contrasts)
 if extra:
  table('pair-records',ledger);table('changes',objects)
  # Additional gates measure causal separation and successful property changes jointly.
  a0=defaultdict(list)
  for z in objects:
   a0[z['model'],z['field']].append(z)
  table('visual-changes',[dict(model=a,field=f,**hits(xs,[('success','correct'),('strict','strict'),('ownership','both')]))for (a,f),xs in a0.items()])
def twin_check(tasks,final):
 # Prove same schedule and parent. Legacy EV metadata predated the explicit token count fields.
 import hashlib
 report=[]
 for a,b in [('3e','3ev'),('3pe','3pev'),('3qe','3qev')]:
  for left,right in [(a,b),(TINY[a],TINY[b])]:
   if not {left,right}<=set(tasks):continue
   p,q=[folder(k)/'config.json'for k in (left,right)]
   c,d=load(p),load(q);branch,_,native,count=channels[b]
   h=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   assert c['view']=='e'and d['view']=='ev'and c['frozen_visual_positions']==0 and c['frozen_event_positions']==2
   old='frozen_event_positions'not in d
   if old:assert right in ('tiny1','3ev')and not real and 'frozen_visual_positions'not in d
   else:assert d['frozen_visual_positions']==count and d['frozen_event_positions']==2
   assert c['understanding_branch']==d['understanding_branch']==branch and c['native_kv']==d['native_kv']==native
   ignore={'view','frozen_visual_positions','frozen_event_positions'}
   if real:ignore.add('init')
   cl,cr=[{key:val for key,val in u.items()if key not in ignore}for u in (c,d)]
   assert cl==cr,(left,right,{key for key in cl.keys()|cr.keys()if cl.get(key)!=cr.get(key)})
   if real:assert c['init']!=d['init']
   else:assert c['init']==d['init']
   def parent(cfg):
    w=Path(cfg['init'])
    receipt=load(w.parent.parent/'report/all-weights'/(w.parent.name+'-'+w.stem.split('-')[1]+'.json'))
    assert str(w)==receipt['path']and receipt['all_finite']and w.stat().st_size==receipt['bytes']and w.stat().st_mtime_ns==receipt['mtime_ns']
    return receipt['sha256']
   lh,rh=parent(c),parent(d)
   assert (lh==rh)==(not real)
   report.append(dict(model=left,baseline=right,updates=cl['additional_updates'],same_initial_weight=lh==rh,lagged_EV_counts=old,
     visual_EV=count,visual_E=0,events=2,common_fields=len(cl),matched_config=h(cl),generator_E=lh,generator_EV=rh,
     E_config_sha256=digest(p),EV_config_sha256=digest(q),sampler_sha256=cl['index_sha256'],manifest_sha256=cl['source']))
 if final:assert len(report)==6
 table('twin-controls',report)
 print('Training controls verified',len(report),'matches',flush=True)
def main():
 args=sys.argv[1:]
 if 'under'in args:under()
 if 'audit'in args or 'score'in args:
  tasks=[k for k in list(TINY.values())+TAGS if completed(k)]
  if 'final'in args:assert set(tasks)==set(TAGS+list(TINY.values()))
  if 'audit'in args:
   phases=sum([audit(tag)for tag in tasks],[])
   table('audit',phases)
   twin_check(tasks,'final'in args)
  if 'score'in args:byview(tasks,'records'in args,rep=4000 if 'quick'not in args else 50)
if __name__=='__main__':main()
