"""Stage byte-identical immutable 3D generator snapshots for repeated multi-rank inference.
The original shared path stays in the training configuration. Hosts without a verified mirror open that path.
"""
from pathlib import Path
import sys,os,hashlib,shutil,json,fcntl
S=Path(os.environ['SAVE2'])
T=Path(os.environ['TMP2'])
names='3pure 3ev 3e 3pev 3pe 3qev 3qe'.split()
def read(p):return json.loads(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while block:=f.read(32<<20):h.update(block)
 return h.hexdigest()
def path_of(phase,k):
 assert phase in ('three','real')and k in names
 d=S/phase
 if k not in ('3pure','3ev'):d=d/'extra'
 return d/k/'step-005000.pt'
def lookup(path,copy=False):
 phase=path.relative_to(S).parts[0];tag=path.parent.name
 assert path==path_of(phase,tag)
 stage=T/phase/'replica10k'/tag
 ref=path.parent.parent/'report/all-weights'/(tag+'-005000.json')
 local=stage/path.name
 stamp=local.with_suffix('.json')
 if not copy and not stamp.is_file():return path
 stage.mkdir(exist_ok=True,parents=True)
 assert stage==stage.resolve()and not local.is_symlink()
 with (stage/'staging.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  spec=read(ref);s=path.stat()
  assert spec['step']==read(path.parent/'finished.json')['step']==5000 and spec['group']==tag and spec['all_finite']
  assert spec['path']==str(path)and spec['bytes']==s.st_size and spec['mtime_ns']==s.st_mtime_ns
  if not stamp.is_file():
   assert copy and not local.exists()
   p=local.with_suffix('.partial');shutil.copyfile(path,p)
   assert p.stat().st_size==s.st_size and sha(p)==spec['sha256']
   p.chmod(0o400);p.replace(local)
   st=local.stat()
   tmp=stamp.with_suffix('.new')
   tmp.write_text(json.dumps(dict(sha256=spec['sha256'],source=str(path),bytes=st.st_size,mtime=st.st_mtime_ns,ctime=st.st_ctime_ns),indent=1));tmp.replace(stamp)
  obj=read(stamp);st=local.stat()
  assert obj==dict(sha256=spec['sha256'],source=str(path),bytes=s.st_size,mtime=st.st_mtime_ns,ctime=st.st_ctime_ns)
  assert st.st_size==s.st_size and st.st_mode&0o222==0
  return local
if __name__=='__main__':
 if sys.argv[1]=='--lookup':
  print(lookup(Path(sys.argv[2])))
 else:
  for name in sys.argv[1:]:
   print('Verified staged copy',lookup(path_of(Path(os.environ['S']).name,name),True),flush=True)
