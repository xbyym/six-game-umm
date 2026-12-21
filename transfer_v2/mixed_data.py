from world import A,G,V,classes,rules,NC,NS,STATES,INDEX,CAT,OLD
import os,json,numpy as np,hashlib,collections
from pathlib import Path
T,S,D=[Path(os.environ[k])for k in ('T','S','D')]
OS=Path(os.environ['OS']);OT=Path(os.environ['OT']);BASE=Path(os.environ['TMP2'])/'base'
TASK=os.environ.get('BRANCH','u')
AUX=TASK.endswith('s')
fixed=json.load(open('mechanics.json'))
def mechanics(g):
 return '\n'.join(fixed[g])

def upstream_understanding(task):
 assert os.environ.get('FROZEN_SOURCE_3D')=='1'and os.environ.get('REAL_STAGE')=='1'and task in ('us','qs')
 return Path(os.environ['SAVE2'])/('real'if os.getenv('RELIGHT_STAGE')=='1'else'three')/task

def local_checkpoint(task,name):
 """Use only a staged replica whose file sizes and timestamps match the selected weights."""
 if os.environ.get('FROZEN_SOURCE_3D')=='1':
  source=upstream_understanding(task)
  ref=json.loads((source/'weights.json').read_bytes())
  assert ref['selected']==json.loads((source/'done.json').read_bytes())['selected']==500
  for rel,spec in ref['files'].items():
   p=source/rel;assert p.stat().st_size==spec['bytes']and p.stat().st_mtime_ns==spec['mtime_ns']
  temp=Path(os.environ['TMP2'])/source.relative_to(Path(os.environ['SAVE2']))
  index=temp/'weights.json'
  if index.is_file()and json.loads(index.read_bytes())==ref:
   for rel,spec in ref['files'].items():
    p=temp/rel
    if not p.is_file()or p.is_symlink()or p.stat().st_size!=spec['bytes']or p.stat().st_mtime_ns!=spec['mtime_ns']:return source/name
   return temp/name
  return source/name
 info=T/task/'weights.json'
 if not info.exists():return S/task/name
 meta=json.loads(info.read_text())
 if meta['selected']!=json.loads((S/task/'done.json').read_text())['selected']:return S/task/name
 for path,stat in meta['files'].items():
  for base in [S,T]:
   f=base/task/path
   if not f.exists()or f.stat().st_size!=stat['bytes']or f.stat().st_mtime_ns!=stat['mtime_ns']:return S/task/name
 return T/task/name
