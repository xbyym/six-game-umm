"""Compare frozen and adapted video generators under identical prompts, noise and eligible state pairs.
Secondary metrics never influence optimization. The source row uses the standardized forward reductions.
"""
from extension import *
from videoio import read
from stages3d import signal,proj,plane,hero
import hashlib
from concurrent.futures import ThreadPoolExecutor
def source(tag):
 return folder(tag,base/'three').parent/'precision'/('fixed-'+tag)
def location(stage,tag):
 if stage=='source':return source(tag)
 if stage=='initial':return folder(tag,base/'three')
 if stage=='finetuned':return folder(tag)
 if stage=='relit':return S/'relight'/('vae'if tag=='vae'else 'transfer/relit-'+tag)
 assert stage in ('original','calibrated','interpreter')and tag!='vae'
 return S/'transfer'/(stage+'-'+tag)
def temp(stage):
 root=Path(os.environ['TMP2'])
 if stage in ('source','initial'):return root/'three'
 return T/'relight' if stage=='relit' else T
def load_index(location,stem,root,final):
 d=location.parent/'videos/rgb'/location.name
 index=d/(stem+'.jsonl')
 if index.exists()and index.with_suffix('.json').is_file():
  doc=load(index.with_suffix('.json'))
  assert doc['verified_all_frames']and doc['count']==2000
  assert digest(index)==doc['index_sha256']and digest(location/'records'/(stem+'.json'))==doc['records_sha256']
  info=rows(index)
 else:
  assert not final,index
  bank=root/'rgb'/location.name/stem
  with ThreadPoolExecutor(10)as pool:info=list(pool.map(lambda f:read(f,only_meta=True),bank.glob('*.zst')))
 assert len(info)==2000
 return {v['uid']:v for v in info}
def hash_map(q):return hashlib.sha256(json.dumps(q,separators=(',',':'),sort_keys=True).encode()).hexdigest()
@lru_cache(None)
def engine(root,phase):
 table=rows(root/'work'/'manifest.jsonl')
 selection={r['uid']:r for r in table if r['split']==phase}
 assert len(selection)==2000
 return selection
@lru_cache(None)
def firsts(root):
 path=base/root.name
 if root.name=='relight':path=base/'real/relight'
 return {k:v[0]for k,v in rows(path/'data/strict-frame-hashes.jsonl')}
@lru_cache(None)
def starts(root,phase):
 from references import rgb
 selected=engine(root,phase)
 def initial(r):
  p=root/'frames'/r['uid']/'0.jpg';a=rgb(p)
  assert digest(p)==r['image']and hashlib.sha256(np.ascontiguousarray(a[...,::-1])).hexdigest()==firsts(root)[r['uid']]
  return r['uid'],hashlib.sha256(a).hexdigest()
 with ThreadPoolExecutor(12)as threads:return dict(threads.map(initial,selected.values()))
def parse(tag,stage,phase,final):
 p=location(stage,tag);step=5000 if tag!='vae'else 0
 stem=f'{phase}-{step:06}';path=p/'metrics'/(stem+'.json')
 if not path.exists():
  assert not final,str(path)
  return None
 cert=dest/'domain-audit'/(p.name+'-'+stage+'-'+stem+'.json')
 if not cert.exists():
  import verify_runs as audit
  old=audit.T;audit.T=temp(stage)
  try:dump(cert,audit_phase(p.name,path))
  finally:audit.T=old
 proof=load(cert);assert proof['metrics_sha256']==digest(path) and proof['records_sha256']==digest(p/'records'/(stem+'.json'))
 raw=load(path);target=units(p/'records'/(stem+'.json'));rh=raw['overall']
 assert raw['clips']==2000 and raw['phase']==phase and raw['mode']=='base'
 if tag!='vae':
  branch,mask,native,count=channels[tag];config={'128':1,'2048':4}
  if branch=='us':config['1280']=4
  assert raw['branch']==branch and raw['native']==native and raw['closed_loop']
  if stage=='source':
   cfg=load(p/'config.json');ck=folder(tag,base/'three').parent/'report/all-weights'/f'{tag}-005000.json'
   assert cfg['fixed']==config and cfg['sha256']==load(ck)['sha256']
   assert cfg['tag']==tag and cfg['training']is False and raw['uniform_reduction']
   assert len(load(p/'independent.json'))==96
   if cfg.get('view'):assert cfg['view']==mask
  elif stage!='initial':assert raw['rms_forward_warps']==config
 root=temp(stage);index=load_index(p,stem,root,final)
 records={r['uid']:r for r in load(p/'records'/(stem+'.json'))['records']}
 public=engine(root,phase)
 rgb=starts(root,phase)
 assert records.keys()==public.keys()==index.keys()==rgb.keys()
 anchors=[];under=[];vis=[];detect_lo=[]
 for uid in sorted(public):
  meta=index[uid];v=public[uid];r=records[uid];z=v['s']
  assert meta['events']==r['events']and meta.get('state_readout')==r.get('state_readout')
  assert meta['condition'][0]==rgb[uid]
  vis.append(meta['sha'])
  if tag=='vae':continue
  anchor=np.array(meta['route'][0]);pair=np.array(meta['route'][1])
  assert anchor.shape==pair.shape==(9,2)
  anchors.append(meta['route'][0])
  gt=proj(hero(v['game'],v['l'],z,z,0.))/2
  detect_lo.append(np.linalg.norm(anchor[0]*320-gt)<=1.)
  if r['events']is not None:under.append(r['events'][:2])
 row=dict(stage=stage,model=tag,**proof,rgb=hash_map(vis),inputs=hash_map(rgb),route=hash_map(anchors),pred=hash_map(under),located=sum(map(int,detect_lo)),total=len(detect_lo),order='auto'if stage=='initial'else'fixed'if tag!='vae'else'vae')
 slices_out=[]
 for group,sm in slices(target,phase):
  if group not in ('all',F,D,'early','late','distinct'):continue
  vals=hits(sm.values(),fields if phase=='testC'else keyfields)
  add={}
  item=rh if group=='all'else raw['games'].get(group)
  if item:
   q=item['all'];add=dict(location=q['hits'],location_n=q['location_n'],location_rate=q['hit'],edge=q['edge'],mae=q['mae'],full=q['full'])
  slices_out.append(dict(stage=stage,model=tag,phase=phase,scope=group,**vals,**add))
 return row,slices_out,target
def coarse(a,phase):
 source=engine(Path(os.environ['TMP2'])/'three',phase);z={}
 for k,u in a.items():
  l=source[u.get('a',k)]['l'];g=u['game']
  # 17 held-out (gangway, NPC) combinations or the gate column and held-out back wall column.
  loc=(l['x'],l['npc'])if g==F else(l['gate'],max(l['walls']))
  z[k]=dict(u,layout=loc)
 return z
def run(final):
 ds=[];contrasts=[];audit=[];network=[]
 rep=4000 if 'quick'not in sys.argv else 50
 for ph in ['testC','keys']:
  stages=(['source','original','calibrated','interpreter','finetuned','relit']if real else ['initial','source'])
  targets={};idx={}
  for k in TAGS+(['vae']if real else []):
   for st in stages:
    if k=='3pure'and st=='interpreter' or k=='vae'and st not in ('finetuned','relit'):continue
    v=parse(k,st,ph,final)
    if not v:continue
    row,score,units0=v
    audit.append(row);ds+=score;targets[k,st]=units0;idx[k,st]=row
    print('Verified',ph,st,k,score[0].get('strict',score[0].get('ownership')),row['located'],flush=True)
  for st in stages:
   group=[z for (k,s),z in idx.items()if st==s and k!='vae']
   if group:
    for field in ['inputs','route']:assert len({r[field]for r in group})==1,(ph,st,field)
  def check(k,a,b,model,ref):
   if (k,a)not in idx or (ref,b)not in idx:return
   old=idx[ref,b];new=idx[k,a]
   if a==b and k!=ref:
    assert new['inputs']==old['inputs']and new['route']==old['route']
   elif a=='source'and b=='initial':
    assert old['inputs']==new['inputs'] and old['route']==new['route']
   elif a in ('calibrated','interpreter','finetuned')and b in ('original','calibrated','interpreter'):
    assert new['inputs']==old['inputs']
    if b!='original':assert new['route']==old['route']
    if a=='calibrated':assert new['pred']==old['pred']
   elif a=='relit' or b=='source':assert new['inputs']!=old['inputs']
   item=targets[k,a];base0=targets[ref,b];cols=fields[:1]if ph=='testC'else keyfields
   for scope,cond in [('all',lambda r:True),('distinct',lambda r:r['pair']in distinct())]if ph=='testC'else [('all',lambda r:True)]:
    first={j:v for j,v in item.items()if cond(v)};prior={j:base0[j]for j in first}
    for how in ['layout','coarse']:
     if how=='coarse':first,prior=coarse(first,ph),coarse(prior,ph)
     for u in matched(first,prior,cols,rep):
      record=dict(phase=ph,scope=scope,model=k,baseline=ref,stage=a,before=b,cluster=how,**u)
      (network if model else contrasts).append(record)
  for k in TAGS:
   if real:
    for a,b in [('original','source'),('calibrated','original'),('interpreter','calibrated'),('finetuned','calibrated'if k=='3pure'else'interpreter'),('finetuned','source'),('relit','finetuned')]:check(k,a,b,False,k)
   else:check(k,'source','initial',False,k)
  for k,ref in compare:
   for st in (['finetuned','relit']if real else ['source']):check(k,st,st,True,ref)
 if final:assert len(audit)==(86 if real else 28),len(audit)
 prefix='domain'if real else 'uniform'
 table(prefix+('-stages'if real else'-scores'),ds)
 table(prefix+'-contrasts',contrasts);table(prefix+'-models',network);table(prefix+'-audit',audit)
if __name__=='__main__':run('final'in sys.argv)
