"""Materialize and rehash the exact shared parent and comparison weights."""
from commonp import *
from reporting.stage_final import lookup
import fcntl
def stage(k):
 assert k in ('initial','implicit','oracle','pred')
 if k=='initial':
  assert not extra
  p=parent()
  a=read(Z/'report/all-weights/S1-010000.json')if pname=='three'else read(Z/'three/extra/report/all-weights/3e-005000.json')
 elif k=='implicit':
  p=crt(k);a=read(S/'extra/report/all-weights/3e-005000.json')
 else:
  p=crt(k)
  reg=base/pname/'report'/'checkpoints'/(k+'-005000.json')
  if reg.exists():a=read(reg)
  else:
   assert read(p.parent/'finished.json')['step']==5000
   a=dict(path=str(p),sha256=digest(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
 q=T/'weights'/(k+'.pt')
 assert a['path']==str(p)and p.stat().st_size==a['bytes']and p.stat().st_mtime_ns==a['mtime_ns']
 with q.with_suffix('.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if not q.exists():
   if k=='implicit'or k=='initial'and pname=='real':
    link(lookup(p,copy=True),q)
   elif extra and (T.parent/'real/weights'/q.name).is_file():link(T.parent/'real/weights'/q.name,q)
   else:
    temp=q.with_suffix('.tmp')
    shutil.copyfile(p,temp)
    assert digest(temp)==a['sha256']
    temp.chmod(0o400);temp.replace(q)
  assert digest(q)==a['sha256']and not (q.stat().st_mode&0o222)
  save(data/(k+'-source.json'),dict(path=str(p.relative_to(Z)),bytes=a['bytes'],mtime_ns=a['mtime_ns'],sha256=a['sha256']))
 print('Verified source',k,a['sha256'][:16],p,flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:stage(k)
