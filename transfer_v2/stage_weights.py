"""Verify the immutable selected understanding checkpoint and stage a local read-only replica for evaluation."""
from pathlib import Path
import json,hashlib,os,sys,shutil,time
S,T=map(lambda k:Path(os.environ[k]),('S','T'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  while block:=f.read(32<<20):h.update(block)
 return h.hexdigest()
def stage(k):
 assert k in ('u','us','q','qs')
 src=S/k;d=T/k;d.mkdir(exist_ok=True)
 meta=json.loads((src/'done.json').read_text())
 weight=src/('best'if k.startswith('q')else 'best.pt')
 files=list(weight.rglob('*'))if weight.is_dir()else [weight]
 stats={}
 for f in files:
  if not f.is_file():continue
  h=sha(f);rel=f.relative_to(src)
  target=d/rel;target.parent.mkdir(exist_ok=True)
  if not target.is_file()or sha(target)!=h:
   tmp=target.with_suffix('.replica');shutil.copy2(f,tmp)
   assert sha(tmp)==h;tmp.replace(target)
  stats[str(rel)]=dict(sha256=h,bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns)
 manifest=dict(branch=k,selected=meta['selected'],files=stats)
 for p in [src,d]:
  path=p/'weights.json';tmp=p/'replica.tmp'
  tmp.write_text(json.dumps(manifest,indent=1));tmp.replace(path)
 print('verified on both disks',k,meta['selected'],len(files),flush=True)
if __name__=='__main__':
 for task in sys.argv[1:]:stage(task)
