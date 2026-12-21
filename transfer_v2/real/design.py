"""Freeze the calibrated daylight data and the seven source weight receipts before adaptation."""
from extension import *
assert real and S.name=='real' and not os.getenv('RELIGHT_STAGE')
def design():
 d=S/'data';cal=load(d/'locator-audit.json')
 assert cal['after_sha']==digest(W/'templates.npz')==digest(d/'templates.npz')
 assert cal['anchors']==digest(W/'anchors.json')==digest(d/'anchors.json')
 assert cal['plan']==digest(T/'gen/plan.npz')
 assert cal['code']==digest(Path(__file__).with_name('fit_locator.py'))
 parent=base/'three'
 refs={}
 for tag in TAGS:
  src=folder(tag,parent);path=src/'step-005000.pt'
  proof=load(src.parent/'report/all-weights'/(tag+'-005000.json'))
  snap=path.stat()
  assert proof['path']==str(path) and proof['all_finite'] and proof['step']==5000
  assert snap.st_mtime_ns==proof['mtime_ns'] and snap.st_size==proof['bytes']
  refs[tag]=dict(parent=str(path),sha=proof['sha256'],branch=list(channels[tag]),tiny=TINY[tag])
 for j in ['tiny','full']:
  a=load(d/('sampler-'+j+'.json'));b=load(parent/'data'/('sampler-'+j+'.json'))
  assert a['manifest']==digest(W/'manifest.jsonl')
  assert a['sha256']==b['sha256'] and a['global_clips']==96
 assert a['min']==a['max']==24
 for k in ('us','qs'):assert load(parent/k/'done.json')['selected']==500
 inputs={k:digest(d/k)for k in ['sampler-tiny.json','sampler-full.json','photo-provenance.json','locator-audit.json','paired-domain.json','strict-frames.json','visibility-physical.json','extended-domain-checks.json','templates.npz','anchors.json','manifest.jsonl','blocks.jsonl']}
 spec=dict(source=refs,controls=inputs,steps=5000,period=500,tiny_steps=500,under_steps=500,views=['original','calibrated','interpreter','finetuned','relit'],skip={'3pure':'interpreter'},eval=['testA','testB','testC','keys'],paired=['testC','keys'])
 file=S/'extra/design.json'
 if file.exists():assert spec==load(file)
 else:
  assert not any((folder(j)/'finished.json').exists()for j in TAGS)
  dump(file,spec)
 print('Checked seven matched 5K parents and common training plan',digest(file),flush=True)
if __name__=='__main__':design()
