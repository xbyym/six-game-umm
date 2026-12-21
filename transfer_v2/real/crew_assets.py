"""Load the workwear, footwear, head/hand support and material sources from MakeHuman CC0 system assets."""
import os,json,hashlib,subprocess as sp,zipfile,concurrent.futures as cf
from pathlib import Path
D=Path(os.environ['TMP2'])/'photo-assets'
URL='https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip'
TOTAL=280737770
def part(lo,hi):
 p=D/'chunks'/f'{lo}_{hi}'
 if p.exists() and p.stat().st_size==hi-lo:return p
 for host in [URL,URL.replace('//files.','//files2.'),URL]:
  t=p.with_suffix('.tmp')
  r=sp.run(['curl','-fsSL','--max-time','95','--retry','1','--range',f'{lo}-{hi-1}',host,'-o',str(t)])
  if r.returncode==0 and t.stat().st_size==hi-lo:
   t.replace(p)
   return p
 raise IOError((lo,hi))
def base_mesh():
 source='https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj'
 path=D/'crew/base.obj'
 digest='8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c'
 if not path.exists():
  sp.run(['curl','-fsSL','--max-time','120','--retry','2',source,'-o',str(path)],check=True)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
 assert b'explicitly released as CC0'in path.read_bytes()[:640]
 spec=dict(source=source,sha256=digest,bytes=path.stat().st_size,license='CC0',filename='crew/base.obj')
 (D/'topology.json').write_text(json.dumps(spec,indent=1))
def main():
 (D/'chunks').mkdir(exist_ok=True)
 sparse=D/'mh-splice.tmp'
 with sparse.open('wb')as f:
  pos=280000000;f.seek(pos);f.write(part(pos,TOTAL).read_bytes())
 with zipfile.ZipFile(sparse)as z:
  files=[a for a in z.infolist()if a.file_size and a.filename.startswith(('clothes/male_worksuit01/','clothes/shoes01/','clothes/shoes04/','clothes/male_casualsuit03/','proxymeshes/male_generic/','eyes/low-poly/','hair/short03/','skins/young_caucasian_male/','skins/young_african_male/')) and not a.filename.endswith('.thumb')]
 ranges=[]
 for a in sorted(files,key=lambda x:x.header_offset):
  begin=a.header_offset;end=min(begin+a.compress_size+600,TOTAL)
  if begin>=pos:continue
  if ranges and ranges[-1][1]+200000>=begin:ranges[-1][1]=max(ranges[-1][1],end)
  else:ranges.append([begin,end])
 length=4<<20
 spans=[(a,min(a+length,b))for start,b in ranges for a in range(start,b,length)]
 with cf.ThreadPoolExecutor(3)as pool,sparse.open('r+b')as f:
  for p,(lo,hi)in zip(pool.map(lambda args:part(*args),spans),spans):
   print('received',lo,hi,flush=True)
   f.seek(lo);f.write(p.read_bytes())
 info={}
 with zipfile.ZipFile(sparse)as z:
  for a in files:
   b=z.read(a.filename)
   assert len(b)==a.file_size and '..'not in a.filename and a.filename.split('/')[0] in ('clothes','proxymeshes','eyes','hair','skins')
   info[a.filename]=dict(sha256=hashlib.sha256(b).hexdigest(),crc32=a.CRC,bytes=len(b))
   p=D/'crew'/a.filename;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
 (D/'crew.json').write_text(json.dumps(dict(url=URL,source='https://static.makehumancommunity.org/assets/assetpacks/',license='CC0',files=info),indent=1))
 base_mesh()
 print('Validated',len(info),'members by ZIP checksums')
if __name__=='__main__':main()
