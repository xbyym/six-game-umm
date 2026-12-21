"""Compact lossless RGB audit files, independent of any model code."""
import os,ctypes as c,json,hashlib
from pathlib import Path
import numpy as np
lib=c.CDLL('libzstd.so.1')
Z=c.c_size_t;P=c.c_void_p
for f,args in [('compressBound',[Z]),('compress',[P,Z,P,Z,c.c_int]),('decompress',[P,Z,P,Z]),('isError',[Z])]:
 fn=getattr(lib,'ZSTD_'+f);fn.argtypes=args;fn.restype=Z
shape=(16,640,640,3)
N=int(np.prod(shape))
def sha(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def put(file,rgb,meta):
 assert rgb.shape==shape and rgb.dtype==np.uint8
 assert sha(rgb[7])==meta['condition'][1]
 meta=dict(**meta,sha=sha(rgb))
 b=json.dumps(meta,separators=(',',':')).encode()
 src=np.ascontiguousarray(rgb)
 dest=np.empty(int(lib.ZSTD_compressBound(N)),np.uint8)
 n=lib.ZSTD_compress(dest.ctypes.data,dest.nbytes,src.ctypes.data,N,1)
 assert not lib.ZSTD_isError(n)
 t=file.with_suffix('.tmp')
 with open(t,'wb')as f:
  f.write(len(b).to_bytes(4,'little'));f.write(b);f.write(dest[:n])
 t.replace(file)
def read(file,only_meta=False,verify=True):
 with open(file,'rb')as f:
  meta=json.loads(f.read(int.from_bytes(f.read(4),'little')))
  if only_meta:return meta
  src=f.read()
 y=np.empty(shape,dtype='uint8')
 n=lib.ZSTD_decompress(y.ctypes.data,N,src,len(src));assert n==N,file
 if verify:
  assert sha(y)==meta['sha'],file
  assert sha(y[7])==meta['condition'][1],file
 return y,meta
def folder():
 return Path(os.environ['T'])/'rgb'/Path(os.environ['GCACHE']).name
def save(info,p):
 t=p.with_suffix('.new');t.write_text(json.dumps(info,ensure_ascii=False,indent=1,default=lambda x:x.item()));t.replace(p)
def short_pairs(rows,count):
 from collections import defaultdict,Counter
 pairs=defaultdict(list)
 for r in rows:pairs[(r['group'],r['game'],r['pair'])].append(r)
 use=[];nums=Counter()
 for (t,g,k),arr in pairs.items():
  assert len(arr)==2
  if nums[t,g]<count:use.extend(arr);nums[t,g]+=1
 return use
def choose(rows,phase):
 if phase=='fast':return short_pairs([r for r in rows if r['split']=='val'],12)
 if phase.startswith('ablate'):
  # Same alternating pairs within each game and split. Every decision is made before any model is scored.
  if phase=='ablate':return sum([short_pairs([r for r in rows if r['split']=='test'+k],100)for k in 'ABC'],[])
  return short_pairs([r for r in rows if r['split']=='test'+phase[-1]],100)
 if phase=='check':return short_pairs([r for r in rows if r['split']=='val'],2)
 if phase=='tiny':
  return [r for g in ('dock','ferry_npc')for r in [x for x in rows if x['game']==g and x['split']=='train'][:50]]
 return [r for r in rows if r['split']==phase]
