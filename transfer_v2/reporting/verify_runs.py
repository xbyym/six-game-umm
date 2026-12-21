"""Reconcile end-of-run artifacts, sampled UID traces, initialization, counts and paired score numerators."""
from pathlib import Path
import json,os,csv,hashlib,sys
import numpy as np
from understanding import S,W,T,dump,load,writecsv
from videoio import choose,read
from world import D,F
from functools import lru_cache
three=os.getenv('WORLD3D')=='1'
def digest(f):
 h=hashlib.sha256()
 with f.open('rb')as b:
  while data:=b.read(32<<20):h.update(data)
 return h.hexdigest()
def immutable(path):
 stat=path.stat()
 key=hashlib.sha256(str(path).encode()).hexdigest()[:22]
 folder=S/'report'/'integrity';folder.mkdir(parents=True,exist_ok=True)
 record=folder/(key+'.json')
 if record.is_file():
  r=load(record);assert r['bytes']==stat.st_size and r['mtime']==stat.st_mtime_ns and r['path']==str(path)
  return r
 item=dict(path=str(path),bytes=stat.st_size,sha256=digest(path),mtime=stat.st_mtime_ns)
 dump(record,item);return item
@lru_cache(1)
def rows():return [json.loads(t)for t in open(W/'manifest.jsonl')]
@lru_cache(None)
def group(tag):return {r['uid']:r for r in choose(rows(),tag)}
def audit_phase(name,path):
 m=load(path)
 root=path.parent.parent
 z=load(root/'records'/path.name)
 assert m['tag']==path.stem
 records=z['records'];p=z['pairs']
 expected=group(m['phase'])
 assert m['clips']==len(expected)==len(records)
 assert sorted(r['uid']for r in records)==sorted(expected)
 assert m['eligible']==len(p)
 if m['phase']in ('testA','testB','testC','ablate','val','fast','check'):
  assert m['clips']==2*len(p)
  assert {k for q in p for k in [q['a'],q['b']]}==set(expected)
  assert len({x['pair']for x in p})==len(p)
 else:
  if m['phase']=='keys':
   assert m['clips']==2000
   for k,n in [('pickup',1000),('repeated',400),('far',600)]:
    assert m['overall']['keys'][k]['step1']['n']==n
 for scene,item in dict(total=m['overall'],**m['games']).items():
  rec=[r for r in records if scene=='total'or r['game']==scene]
  ps=[r for r in p if scene=='total'or r['game']==scene]
  assert len(rec)==item['n']and len(ps)==item['pairs']
  assert sum(min(x['margin_a'],x['margin_b'])>=.25 and x['err']<=.45 for x in ps)==item['strong']
  assert sum(min(x['margin_a'],x['margin_b'])>0 for x in ps)==item['both']
  assert sum(v['flipped']for v in ps)==item['flip']['correct']
  loc=[a[2]for r in rec for a in r['frames'] if a[2]is not None]
  assert len(loc)==item['all']['location_n']and sum(v<=8 for v in loc)==item['all']['hits']
  assert all(len(r['frames'])==16 for r in rec)
  if m['source']!='pixel':
   assert all((r['events']is None)==(m['source']=='pure')for r in rec)
  for r in rec:
   if r['under']is not None:
    assert all((c is None or c==(set(a)==set(b)))for a,b,c in zip(expected[r['uid']]['events'],r['events'],r['under'],strict=True))
 # Base intervention records intentionally point to original test clips, not duplicate files.
 if not m.get('reused'):
  folder=T/'rgb'/name/m['tag']
  assert {f.stem for f in folder.glob('*.zst')}==set(expected)
  for i in np.linspace(0,len(records)-1,5,dtype=int):
   item=records[i];uid=item['uid']
   a,meta=read(folder/(uid+'.zst'))
   assert meta['uid']==uid and meta['events']==item['events'] and meta['step']==m['step'] and meta['mode']==m['mode']
   assert a.shape==(16,640,640,3)
 return dict(branch=name,phase=m['phase'],step=m['step'],mode=m['mode'],clips=len(records),pairs=len(p),metrics_sha256=digest(path),records_sha256=digest(root/'records'/path.name))
def checkpoint(name):
 d=S/name
 a=load(d/'finished.json')
 pixel=name.startswith('pixel')
 if pixel:
  cfg=load(d/'config.json')
  tiny=name=='pixel_tiny'
  assert three and load(S/'gate.json')['pixel_required']
  assert cfg['unique_clips']==cfg['training_size']==(100 if tiny else 20000)
  assert a['step']==cfg['steps']==a['updates']==(500 if tiny else 5000)
  assert cfg['parameters']==116676096 and cfg['lora_layers']==504
  assert cfg['solver']=='Euler' and cfg['shift']==2.0 and cfg['cfg'] is False and cfg['inference_steps']==4
  assert cfg['manifest_sha256']==digest(W/'manifest.jsonl') and cfg['parent_snapshot']==digest(S/'pixel-weights.json')
  visits=load(d/'exposure.json')
  assert visits['train_only'] and visits['sample_hash']==cfg['sample_hash']
  assert visits['total']==6*a['updates'] and cfg['global_clips']==6 and cfg['blocks']==12
  assert visits['ordered_uids']==[r['uid']for r in choose(rows(),'tiny'if tiny else 'train')]
  assert (visits['minimum'],visits['maximum'])==((30,30)if tiny else (1,2))
  assert cfg['lora_rank']==16 and cfg['image_tokens']==1600
  if not tiny:assert (d/'metrics'/'fast-000000.json').is_file()
  for i in range(500,a['step']+1,500):
   assert (d/f'step-{i:06}.safetensors').stat().st_size>=cfg['parameters']*2
   assert (d/'metrics'/f'fast-{i:06}.json').exists()
  for group in (['tiny'] if tiny else ['val','testA','testB','testC','keys']):
   assert (d/'metrics'/f"{group}-{a['step']:06}.json").is_file()
  return immutable(d/f"step-{a['step']:06}.safetensors")
 cfg=load(d/'config.json')
 assert a['step']==cfg['steps']
 assert a['updates']==cfg['additional_updates']==(500 if name.startswith('tiny')else 5000)
 assert cfg['tokens']=={'first':100,'route':10,'future':200,'total':310}
 assert cfg['frames']==17 and cfg['resolution']==640 and cfg['patch']==4 and cfg['fps']==4
 assert cfg['global_batch']==cfg['accum']*cfg['micro']*6==2*cfg['global_clips']
 assert cfg['training_start']==(0 if three else 5000)
 assert cfg['parent_step']==(10000 if three else 5000)
 assert not cfg['external_event_input']and not cfg['external_state_input']and not cfg['generator_state_loss']
 assert cfg['source']==digest(W/'manifest.jsonl')
 if not three:
  tag=name[1]
  assert cfg['parent']=={'0':'pure5k','1':'native_ev','2':'ev','3':'g6'}[tag]
  assert cfg['native_kv']==(tag=='1')
  assert cfg['auxiliary_state_loss_in_understanding']==(name[0]=='S')
  assert cfg['sampler']=='72+24'if cfg['global_batch']==192 else cfg['sampler']=='216+72'
  base=load(S/'data'/('sampler-'+str(cfg['global_batch'])+'.json'))
  assert cfg['index_sha256']==base['sha256']
  assert cfg['fresh']==48000 and cfg['replay']==26800 and cfg['blocks']==149600
 else:
  tiny=name.startswith('tiny');prior=load(S/'selection.json')
  assert name in ('tiny0','tiny1','3pure','3ev')
  meta=load(S/'data'/('sampler-tiny.json' if tiny else 'sampler-full.json'))
  ev=name in ('tiny1','3ev')
  assert cfg['global_batch']==meta['global_blocks']==192 and cfg['global_clips']==meta['global_clips']==96
  assert cfg['source']==meta['manifest'] and cfg['index_sha256']==meta['sha256']
  assert cfg['fresh']==meta['unique_clips']==(100 if tiny else 20000)
  assert cfg['replay']==0 and cfg['blocks']==cfg['fresh']*2
  assert cfg['init']==prior['parent_ev'if ev else'parent_pure']
  assert cfg['native_kv']==ev and cfg['understanding_branch']==(prior['branch']if ev else None)
  assert cfg['auxiliary_state_loss_in_understanding']==(ev and prior['branch']=='us')
 if not name.startswith('tiny'):assert (d/'metrics'/f"fast-{cfg['training_start']:06}.json").is_file()
 for step in range(cfg['training_start']+500,a['step']+1,500):
  f=d/f'step-{step:06}.pt'
  assert f.is_file() and f.stat().st_size>=cfg['parameters']*2
  assert (d/'metrics'/f'fast-{step:06}.json').exists()
 if name.startswith('tiny'):assert (d/'metrics'/'tiny-000500.json').exists()
 else:
  for k in ['val','testA','testB','testC','keys']+([]if three else ['test','special']):
   assert (d/'metrics'/f"{k}-{a['step']:06}.json").exists()
 return immutable(d/f"step-{a['step']:06}.pt")
def verify(names=None):
 folder=S/'report'/'checked';folder.mkdir(exist_ok=True,parents=True)
 for path in sorted(S.glob('*/metrics/*.json')):
  d=path.parent.parent
  name=d.name
  if names and name not in names:continue
  out=folder/(name+'_'+path.name)
  if out.exists()and out.stat().st_mtime>=max(path.stat().st_mtime,(d/'records'/path.name).stat().st_mtime):continue
  audit=audit_phase(name,path)
  dump(out,audit)
  print('verified scores',name,path.stem,audit['clips'],flush=True)
 items=[load(f)for f in sorted(folder.glob('*.json'))]
 if items:writecsv(S/'report'/'phase-checks.csv',items)
 weights=[]
 for d in sorted(S.iterdir()):
  if not d.is_dir():continue
  if (d/'weights.json').exists():
   m=load(d/'weights.json')
   for filename,entry in m['files'].items():
    f=d/filename
    assert f.stat().st_size==entry['bytes'] and f.stat().st_mtime_ns==entry['mtime_ns']
    weights.append(dict(group=d.name,step=m['selected'],path=str(f),bytes=entry['bytes'],sha256=entry['sha256']))
  elif (d/'finished.json').exists():
   a=checkpoint(d.name)
   weights.append(dict(group=d.name,step=load(d/'finished.json')['step'],**a))
 if weights:writecsv(S/'report'/'checkpoints.csv',weights)
 for before,after in [('u','us'),('q','qs')]:
  if not three and (S/after/'done.json').exists():
   first=load(S/before/'done.json');second=load(S/after/'done.json')
   assert first['selected']==second['selected']==second['updates']
   if before=='q':assert load(S/before/'config.json')==load(S/after/'config.json')
 if not three:
  configs=[load(d/'config.json')for d in [S/t for t in ['G0','G1','G2','G3','S1','S2','S3']]if (d/'finished.json').exists()]
  for k in ('source','index_sha256','optimizer','global_batch','lr','seed','steps','training_start','wan_full','fresh','replay'):
   assert len({json.dumps(cfg[k])for cfg in configs})<=1,k
  pairs=[]
  for i in '123':
   a,b='G'+i,'S'+i
   if not (S/b/'config.json').is_file():continue
   u,v=[load(S/t/'config.json')for t in (a,b)]
   diff={k for k in u.keys()|v.keys() if k not in u or k not in v or u[k]!=v[k]}
   assert diff=={'auxiliary_state_loss_in_understanding','understanding_branch'},(a,b,diff)
   assert not u['auxiliary_state_loss_in_understanding'] and v['auxiliary_state_loss_in_understanding']
   assert u['understanding_branch']+'s'==v['understanding_branch']
   step=u['understanding_step']
   info=load(S/'data/understanding-sampler.json')['prefixes'][str(step)]
   for config in [u,v]:
    assert load(S/config['understanding_branch']/'done.json')['selected']==step
   pairs.append(dict(event=a,state=b,understanding_updates=step,paired_generator_keys=len(u)-len(diff),
    changed_fields=','.join(sorted(diff)),init=u['init'],understanding_indices=info['indices_sha256'],
    generator_indices=u['index_sha256'],generator_updates=u['additional_updates'],
    both_finished=all((S/t/'finished.json').is_file()for t in (a,b))))
  if pairs:writecsv(S/'report'/'state-controls.csv',pairs)
 print('verified',len(weights),'selected files and',len(items),'phases',flush=True)
if __name__=='__main__':verify(sys.argv[1:])
