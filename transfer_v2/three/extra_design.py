"""Lock the E/EV comparison to matched initialization, sampler, budget and validation-only selection."""
import os,json,hashlib,sys
from pathlib import Path
S=Path(os.environ['S']);P=Path(os.environ['SAVE2']);T=Path(os.environ['T'])
assert S==P/'three'
def load(f):return json.loads(f.read_bytes())
def digest(f):
 h=hashlib.sha256()
 with f.open('rb')as s:
  while a:=s.read(16<<20):h.update(a)
 return h.hexdigest()
def pre():
 d=S/'extra';d.mkdir(exist_ok=True)
 src=load(S/'selection.json')
 assert src['source']=='S1'and src['branch']=='us'
 q={t:load(P/t/'metrics/val-010000.json') for t in ('G3','S3')}
 assert all(m['source']=='q27'and not m['native']and m['phase']=='val'and m['overall']['pairs']==144 for m in q.values())
 pick=max(q,key=lambda t:q[t]['overall']['strong'])
 assert pick=='S3'
 choices={'3e':('S1','us','e',True),'3ev':('S1','us','ev',True),'3pure':('G0','none','direct_text',False),
  '3qev':(pick,'qs','ev',False),'3qe':(pick,'qs','e',False),'3pev':('S2','us','ev',False),'3pe':('S2','us','e',False)}
 refs={}
 for t in sorted({q[0]for q in choices.values()}):
  v=load(P/'report/all-weights'/f'{t}-010000.json')
  p=P/t/'step-010000.pt'
  assert v['all_finite']and v['path']==str(p) and digest(p)==v['sha256']
  refs[t]=v['sha256']
 whole=load(S/'data/sampler-full.json')
 assert whole['manifest']==digest(T/'work/manifest.jsonl')and whole['min']==whole['max']==24
 cfg=dict(branches=choices,source_sha256=refs,selected=pick,validation={k:v['overall']['strong']for k,v in q.items()},n=144,
  source_rule='S1 was selected for the original 3D EV run. E uses its exact initialization. 27B chooses the larger held-out 2D val count, with G3 winning ties. The UMM projected controls share the state-supervised interpreter with the native run.',
  updates=5000,every=500,under=500,sampler=whole,notes='Only E positions in E runs, from the first 3D update. 2D parents trained on EV. No direct state, no event labels or logits.',
  understanding=load(S/'data/understanding-sampler.json')['prefixes']['500']['indices_sha256'])
 dest=d/'design.json'
 if dest.exists():assert cfg==json.loads(dest.read_bytes())or json.loads(json.dumps(cfg))==load(dest)
 else:dest.write_text(json.dumps(cfg,indent=1))
 print('Initializations and samplers verified',cfg['validation'],cfg['selected'],flush=True)
if __name__=='__main__':pre()
