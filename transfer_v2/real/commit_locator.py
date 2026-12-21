"""Seal the common A-only template. This command must run before training or opening the warm test archive."""
from fit_locator import root,T,S,W,digest,shutil,np,json,Path
import sys,os
def cp(a,b):
 if b.is_file()and digest(a)==digest(b):return
 temp=b.with_suffix('.candidate');shutil.copyfile(a,temp);temp.replace(b)
 assert digest(a)==digest(b)
def prepare():
 assert os.getenv('REAL_STAGE')=='1' and not os.getenv('RELIGHT_STAGE')
 assert not (S/'us/done.json').exists()and not (S/'relight/data/templates.npz').exists()
 d=S/'data';proof=json.loads((root/'calibration.json').read_bytes())
 assert all(digest(W/k)==v for k,v in proof['inputs'].items())
 assert proof['after_sha']==digest(root/'fit.npz') and proof['before_sha']==digest(root/'prior-templates.npz')
 assert proof['data_count']==27784
 for g,v in proof['train'].items():
  assert v['history'][-1]['bad']==0
  assert proof['after_dev'][g][0]>=proof['before_dev'][g][0]and proof['after_dev'][g][0]/proof['after_dev'][g][1]>.99
 for k in ['templates.npz','anchors.json','detector.json']:cp(root/('prior-'+k),d/('before-camera-'+k))
 if 'verify'not in sys.argv:
  assert digest(W/'templates.npz') in (proof['before_sha'],proof['after_sha'])
  for f in (d,W):cp(root/'fit.npz',f/'templates.npz')
  print('Camera templates selected on training and development only',proof['after_dev'])
  return
 cp(W/'anchors.json',d/'anchors.json')
 for location in (W,d):assert digest(location/'templates.npz')==proof['after_sha']
 detail=json.loads((d/'detector.json').read_bytes())
 assert len(detail)==4 and all(q['n']==10000 and q['incorrect']==0 and q['mean']<1e-4 for q in detail.values())
 assert len(json.loads((W/'anchors.json').read_bytes()))==27784
 plan=np.load(T/'gen/plan.npz')
 assert np.max(np.abs(plan['route'][:,0,0]-plan['xy'][:,0]))<1e-6
 proof.update(anchors=digest(d/'anchors.json'),plan=digest(T/'gen/plan.npz'),blocks=detail,code=digest(Path(__file__).with_name('fit_locator.py')))
 (d/'locator-audit.json').write_text(json.dumps(proof,indent=2))
 print('Calibrated action starts',detail)
if __name__=='__main__':prepare()
