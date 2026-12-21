"""Independent P0 trace audit. Never read by training or inference."""
from commonp import *
from references import C,rgb,small,pairs0,load_manifest
from videoio import read as unpack,sha as rgbsha,choose
from measure import compare,probes,margin,valid_actions,summarize
from stages3d import detect,proj,plane
from trace_audit import track
import cv2
cv2.setNumThreads(1)
templates=dict(np.load(W/'templates.npz'))
manifest=load_manifest()
alias=read(W/'noise-aliases.json')if pname=='real'else{}
identity=read(data/'checks.json')
assert identity['manifest']==digest(W/'manifest.jsonl')and identity['templates']==digest(W/'templates.npz')
if pname=='real':assert digest(W/'noise-aliases.json')==identity['noise']
def prefix_cmp(p,images):
 a,b=p['a'],p['b'];q=C/(a+'~'+b+'.npz')
 with np.load(q)as ref:
  ids=ref['idx'];take=ids<8*320*320
  if take.sum()<64:return dict(prefix_n=int(take.sum()),prefix_strict=None)
  idx=ids[take];ar,br=[ref[k][take].astype('i2') for k in ['ga','gb']]
 y,z=[images[k].reshape(-1,3)[idx].astype('i2') for k in [a,b]]
 sa,ea,_=margin(ar,br,y);sb,eb,_=margin(br,ar,z)
 return dict(prefix_n=len(idx),prefix_strict=min(sa,sb)>=.25 and max(ea,eb)<=.45,prefix_min=min(sa,sb),prefix_err=max(ea,eb))
def test(tag,ph,step):
 prev=tag=='previous'
 mode='implicit'if prev else use[tag]
 oracle=mode=='oracle'
 where=metrics_home(tag);key=phase_id(ph,step)
 f=where/'records'/(key+'.json');g=where/'metrics'/f.name
 d=rgb_home(tag)/key;receipt=audit_file(tag,ph,step)
 stamps=dict(records=digest(f),metrics=digest(g),code=digest(Path(__file__)),input=digest(data/'checks.json'),manifest=identity['manifest'],rgb=digest(d/'complete.json'))
 if receipt.exists()and read(receipt)['inputs']==stamps:
  print('Already verified',domainroot.name,tag,key,flush=True);return
 a=read(f);m=read(g)
 ref=read(d/'complete.json')
 assert all(m[k]==v for k,v in ref.items())
 assert m['mode']=='base' and m['closed_loop']and not m['reference']and m['step']==step and m['phase']==ph
 if not prev:
  assert m['p0']==tag and m['p0_input']==mode and m['generator']==from_net[tag]and m['privileged']==oracle
  assert m['native']==(tag=='implicit') and m['branch']==('none'if oracle else'us') and m['source']==('engine'if oracle else'umm')
  assert m['rms_forward_warps']=={'128':1,'2048':4,'1280':4}
 refs=choose(manifest,ph);truth={r['uid']:r for r in refs}
 recs={q['uid']:q for q in a['records']};ps={q['pair']:q for q in a['pairs']}
 couples=pairs0(refs)
 assert len(recs)==len(refs)==len(a['records'])==m['clips'] and list(truth)==list(recs)
 assert len(couples)==len(a['pairs'])==len(ps)==m['eligible']==m['candidates']==(0 if ph=='keys'else len(refs)//2)
 assert {p.stem for p in d.glob('*.zst')}==set(recs)
 assert m['overall']==json.loads(compact(summarize(a['records'],a['pairs'])))
 assert m['overall']['strong']==sum(v['strong']for v in ps.values())
 def work(group):
  images={};obs=[]
  for r in group:
   u=r['uid'];rec=recs[u];x=rgb(T/'frames'/u/'0.jpg')
   y,t=unpack(d/(u+'.zst'))
   assert t['uid']==u and t['step']==step and t['mode']=='base'and t['donor']is None
   assert t['condition']==[rgbsha(x),rgbsha(y[7])]and t['events']==rec['events']and t.get('state_readout')==rec.get('state_readout')
   if not prev:assert t['p0']==dict(run=tag,network=from_net[tag],input=mode,privileged=oracle)
   assert (rec.get('state_readout')is not None)==(mode=='implicit')
   assert all(rec[k]==r.get(k)for k in ('uid','kind','layout','group','code','level','pair','game'))
   pred=to_int(r['game'],rec['events']);target=to_int(r['game'],r['events']);valid=valid_actions(r)
   assert rec['under']==[p==q if ok else None for p,q,ok in zip(pred,target,valid,strict=True)]
   assert len(pred)==4 and (not oracle or pred==target)
   with np.load(C/(u+'.npz'))as ref:
    assert ref['first'].item()==t['condition'][0]
    assert probes(r,ref,y)==rec['probes']
   for j,img in enumerate([x,y[7]]):
    anchor=detect(img,r['game'],templates)
    routes=track(r['game'],tuple(r['actions'][2*j:2*j+2]),tuple(anchor))
    assert np.array_equal(routes,t['route'][j])
   start_ok=bool(np.linalg.norm(np.array(t['route'][0][0])-proj(plane(r['game'],r['s'][0]))/640)<1.e-5)
   if len(group)==2:images[u]=np.stack([small(v)for v in y])
   noise=[sha(str((alias.get(r['image'],r['image']),r['actions'][:2*j+2],j)).encode())[:12]for j in (0,1)]
   obs.append(dict(uid=u,game=r['game'],rule=r['code'],layout=r.get('layout'),pair=r.get('pair'),kind=r.get('kind'),group=r['group'],
    target=target,labels=pred,valid=valid,first_two=logical(rec['under'][:2]),last_two=logical(rec['under'][2:]),correct=logical(rec['under']),
    exact_input=pred[:2]==target[:2],all_inputs=pred==target,start_ok=start_ok,first=t['condition'][0],noise=noise,
    path=rgbsha(np.array(t['route'][0],'f')),prefix=rgbsha(y[:8]),mid=t['condition'][1],path2=rgbsha(np.array(t['route'][1],'f')),output=t['sha']))
  row=None
  if len(group)==2:
   a,b=group;x,z=obs
   p=ps[a['pair']]
   assert compare(a,b,recs[x['uid']],recs[z['uid']],images)==p
   assert a['actions']==b['actions']and a['rule']!=b['rule'] and b['image']==a['image']
   assert all(x[k]==z[k]for k in ('first','noise','path','start_ok'))
   row=dict(pair=p['pair'],a=p['a'],b=p['b'],group=p['group'],kind=p['kind'],game=p['game'],layout=p['layout'],first=p['first'],
    strict=p['strong'],direction=p['ok'],flipped=p['flipped'],strength=p['strength'],err=p['err'],under=p['under'],
    exact_input=x['exact_input']and z['exact_input'],prediction_same=x['labels'][:2]==z['labels'][:2],output_same=x['prefix']==z['prefix'],**prefix_cmp(p,images))
   assert (row['first']<2)==(x['target'][:2]!=z['target'][:2])
   if row['first']>=2:assert not row['prefix_n']
   if row['output_same'] and row['prefix_n']>=64:assert not row['prefix_strict']
  return obs,row
 batch=couples or [(q,)for q in refs]
 tests=[];clips={}
 with ThreadPoolExecutor(int(os.getenv('TRACE_WORKERS','9')))as pool:
  for hs,z in pool.map(work,batch):
   if z:tests.append(z)
   for q in hs:clips[q['uid']]=q
 cliplist=[clips[q]for q in truth]
 controls=sha(compact([[q[k]for k in ('uid','first','target','path','noise')]for q in cliplist]))
 teacher=sha(compact([q['labels'][:2]for q in cliplist]))
 results=dict(tag=tag,domain=domainroot.name,phase=ph,step=step,inputs=stamps,controls=controls,events=teacher,records=cliplist,pairs=tests)
 assert len(cliplist)==len(refs)and len(tests)==len(ps)
 save(receipt,results,True)
 print('P0 verified',domainroot.name,tag,key,len(cliplist),'start',sum(x['start_ok']for x in cliplist),'pass',m['overall']['strong'],'of',len(tests),
   'prefix eligible',sum(q['prefix_strict']is not None for q in tests),'collisions',sum(q['first']<2 and q['prediction_same']for q in tests),flush=True)
def run(tag,optional=None):
 assert tag in ('implicit','pred','previous')
 for phase,step in evals(tag):
  if optional and phase not in optional:continue
  test(tag,phase,step)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
