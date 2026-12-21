"""Predefined 3D choice and fallback gates. No blind record is read to pick a parent."""
import json,os,sys,math
from pathlib import Path
S2=Path(os.environ['SAVE2']);S=S2/'three'
assert Path(os.environ['S'])==S
def read(p):return json.loads(p.read_text())
def write(p,d):
 if p.exists():assert read(p)==d
 else:
  temp=p.with_suffix('.new')
  temp.write_text(json.dumps(d,indent=2,ensure_ascii=False));temp.replace(p)
 print(json.dumps(d,ensure_ascii=False,indent=1))
def select():
 info={}
 for group,task in [('G1','u'),('S1','us')]:
  d=S2/group
  assert read(d/'finished.json')['step']==10000
  m=read(d/'metrics/val-010000.json')
  assert m['phase']=='val'and m['step']==10000 and m['clips']==288
  assert m['branch']==task and m['native']
  assert (d/'step-010000.pt').exists()and(S2/task/'best.pt').exists()
  info[group]=dict(umm=task,strong=m['overall']['strong'],pairs=m['overall']['pairs'],score=m['overall']['strong_rate'])
 assert read(S2/'G0/finished.json')['step']==10000
 assert (S2/'G0/step-010000.pt').exists()
 winner=max(info,key=lambda k:info[k]['score'])
 pick=dict(candidates=info,rule='full paired validation accuracy, G1 wins exact ties',source=winner,branch=info[winner]['umm'],parent_ev=str(S2/winner/'step-010000.pt'),parent_pure=str(S2/'G0/step-010000.pt'))
 write(S/'selection.json',pick)
def gate():
 tests={}
 for t in ['tiny0','tiny1','3pure','3ev']:
  train=t.startswith('tiny')
  step=500 if train else 5000
  assert read(S/t/'finished.json')['step']==step
  def metric(phase):
   m=read(S/t/'metrics'/f'{phase}-{step:06}.json')
   assert m['phase']==phase and m['step']==step
   return m['overall']
  def combine(values,key):
   values=list(values)
   if key=='strong':a,b=sum(m['strong']for m in values),sum(m['pairs']for m in values)
   elif key=='person':a,b=sum(m['all']['hits']for m in values),sum(m['all']['location_n']for m in values)
   else:
    v=[m['details'][key]['positive']for m in values if key in m['details']]
    a,b=sum(r['correct']for r in v),sum(r['n']for r in v)
   assert 0<=a<=b and b>0,(t,key,a,b)
   rate=a/b
   threshold={'strong':.8,'person':.90,'key':.7,'parcel':.7}[key]
   return dict(correct=a,n=b,score=rate,threshold=threshold,passed=rate>=threshold)
  scores=[metric('tiny')]if train else [metric('test'+s)for s in 'ABC']
  # Check the key at first pickup on the dedicated key set. Tiny uses the 100 training cases.
  stats={k:combine(scores,k)for k in ('strong','person','parcel','key')}
  if not train:
   key=metric('keys')['keys']['pickup']['step1'];assert key['n']>0
   stats['key_first']=dict(correct=key['correct'],n=key['n'],score=key['accuracy'],threshold=.7,passed=key['accuracy']>=.7)
  tests[t]=dict(measures=stats,passed=all(v['passed']for v in stats.values()))
 write(S/'gate.json',dict(criteria='If any paired, pickup or motion criterion fails on either small model or the tiny check, attempt PixelUMM adaptation.',tests=tests,pixel_required=any(not v['passed']for v in tests.values())))
if __name__=='__main__':{'select':select,'gate':gate}[sys.argv[1]]()
