"""Frozen model adapters for visual and event positions. No probabilities, states or labels enter Video."""
from cache import *
from encode import getframe
from featspec import dims,specs
which=os.environ.get('SOURCE','umm')
mask=os.getenv('VIEW','ev')
assert mask in ('ev','e')
event_only=mask=='e'
if event_only:assert which in ('umm','q27') and os.getenv('WORLD3D')=='1'
native=os.getenv('NATIVE_KV')=='1'
joint=False
kind='native' if native else ('q27' if which=='q27' else 'projected')
def restore_source():
 if which=='pure':return None
 if which=='q27':
  from qjob import frozen
  assert TASK.startswith('q')
  return frozen()
 assert TASK.startswith('u')
 if TASK=='u0':torch.manual_seed(1214)
 m=Full()
 if TASK=='u0':m=load_parent(m)
 else:
  path=local_checkpoint(TASK,'best.pt')
  ck=load(path)
  from mixed_data import upstream_understanding
  expected=(upstream_understanding(TASK) if os.environ.get('FROZEN_SOURCE_3D')=='1'else S/TASK)/'done.json'
  assert ck['step']==json.load(open(expected))['selected']
  m.load_state_dict(ck['model'],strict=True)
 return m.eval().requires_grad_(False)
@lru_cache(None)
def basis(n):
 return (torch.randn(n,128,generator=torch.Generator().manual_seed(557))/n**.5).to('cuda',BF)
def project(x):
 return F.rms_norm(x,(x.shape[-1],),eps=1e-6)@basis(x.shape[-1])
def prompt(rows):
 return torch.tensor([[INDEX[(r['game'],r['rule'])],*[A.index(a) for a in r['actions']]]for r in rows],device='cuda',dtype=torch.long)
@torch.no_grad()
def features(model,sel,rgb,collect=None,all_actions=False,verify=False,readout=None):
 collect=collect or [kind]
 n=len(rgb);ri,a,b=sel.T;row=torch.arange(n,device='cuda')[:,None]
 ab=torch.stack([a,6+a*6+b],1)
 if which=='q27':assert collect==['q27'] and not all_actions and not model.training
 else:assert not model.training
 Vn=400 if which=='q27' else 529
 ew=42 if all_actions else 2
 result={};where=None;nv=0;npv=0;actual=0
 for k in collect:
  shp=list(dims(k))
  shp[2 if k=='native' else 1]=Vn+ew
  result[k]=torch.empty((n,*shp),device='cuda',dtype=BF)
 def prepare(types,idx):
  nonlocal where
  if where is None:
   ev=idx+1 if all_actions or which=='q27' else idx[row,ab]+1
   starts=(types==2).to(torch.int32).argmax(-1)
   where=torch.cat([starts[:,None]+torch.arange(Vn,device='cuda'),ev],1)
   if verify:
    assert (types[row,where[:,:Vn]]==2).all() and (types[row,where[:,Vn:]]==4).all()
    assert (types.eq(2).sum(1)==Vn).all()
 def tap(i,k,v,types,idx):
  nonlocal nv
  assert nv==i and k.shape==v.shape==(n,2,types.size(1),128)
  prepare(types,idx)
  for j,t in enumerate([k,v]):result['native'][:,i,j].copy_(t.transpose(1,2)[row,where])
  nv+=1
 def emit(i,x,types,idx):
  nonlocal npv
  assert npv==i
  prepare(types,idx)
  k='q27' if which=='q27' else 'projected'
  result[k][:,i].copy_(project(x[row,where]))
  npv+=1
 want=readout is not None and AUX
 if want:assert not all_actions and not readout
 if which=='q27':
  logits=model(rgb,sel,emit=emit)
  if want:aux=model.state_logits
 else:
  orig=F.scaled_dot_product_attention
  def audited(q,k,v,*args,**kwargs):
   nonlocal actual
   if k.size(1)==16 and k.size(2)==model.L:
    assert nv==actual+1
    for j,t in enumerate([k,v]):assert torch.equal(t[:,::8].transpose(1,2)[row,where],result['native'][:,actual,j])
    actual+=1
   return orig(q,k,v,*args,**kwargs)
  if verify and 'native' in collect:F.scaled_dot_product_attention=audited
  try:
   logits=model(rgb,ri,emit=emit if 'projected' in collect else None,kv_sink=tap if 'native' in collect else None,states=want)
   if want:logits,aux=logits;aux=aux[row,ab]
  finally:F.scaled_dot_product_attention=orig
  if not all_actions:logits=logits[row,ab]
 if 'native' in collect:assert nv==36 and (not verify or actual==36)
 if any(k!='native'for k in collect):assert npv==36
 if want:
  # Diagnostic readout from the current recipient. Never concatenated with generator memory.
  assert aux.shape==(n,2,9)and aux.isfinite().all()
  readout.extend((aux>0).to(torch.uint8).tolist())
 return result,logits
def intervene(z,action):
 if event_only:
  assert action=='base'
  axis=3 if native else 2
  assert z.shape[axis]==(402 if which=='q27' else 531)
  return z.narrow(axis,z.shape[axis]-2,2).contiguous()
 if action=='base':return z
 axis=3 if native else 2
 v,e=torch.split(z,[z.size(axis)-2,2],dim=axis)
 assert action in ('noe','nov')
 return (v if action=='noe' else e).contiguous()
