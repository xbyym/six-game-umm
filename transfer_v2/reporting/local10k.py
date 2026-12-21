"""Make one verified local copy for multi-rank evaluation. Originals are always read-only."""
from pathlib import Path
import sys,os,hashlib,csv,json,shutil
S=Path(os.environ['SAVE2'])
T=Path(os.environ['TMP2'])/'replica10k'
def checksum(p):
 h=hashlib.sha256()
 with open(p,'rb') as src:
  while chunk:=src.read(32<<20):h.update(chunk)
 return h.hexdigest()
def locate(tag,copy=False):
 assert tag in ['G0','G1','G2','G3','S1','S2','S3']
 path=S/tag/'step-010000.pt'
 local=T/tag/path.name;receipt=local.with_suffix('.json')
 if not copy and not receipt.is_file():return path
 with (S/'report/checkpoints.csv').open(encoding='utf-8-sig')as f:
  entry,=[x for x in csv.DictReader(f) if x['group']==tag and x['path']==str(path)]
 st=path.stat()
 assert int(entry['step'])==10000 and st.st_size==int(entry['bytes']) and st.st_mtime_ns==int(entry['mtime'])
 if copy and not receipt.exists():
  local.parent.mkdir(exist_ok=True,parents=True)
  part=local.with_suffix('.incomplete')
  shutil.copyfile(path,part)
  assert part.stat().st_size==st.st_size and checksum(part)==entry['sha256']
  part.replace(local)
  receipt.write_text(json.dumps(dict(entry=entry,mtime=local.stat().st_mtime_ns)))
 if receipt.is_file():
  r=json.loads(receipt.read_text())
  assert entry==r['entry'] and r['mtime']==local.stat().st_mtime_ns and st.st_size==local.stat().st_size
  return local
 return path
if __name__=='__main__':
 for tag in sys.argv[2:]:print(locate(tag,sys.argv[1]=='stage'),flush=True)
