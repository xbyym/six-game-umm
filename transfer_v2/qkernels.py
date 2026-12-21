"""Reuse Triton configurations from a local numerical/gradient test. Only FLA is affected."""
import os,sys,json
from pathlib import Path
from triton.runtime.autotuner import Autotuner, Heuristics
def tuners():
 for name,mod in list(sys.modules.items()):
  if not name.startswith('fla.') or mod is None:continue
  for k,v in list(vars(mod).items()):
   while isinstance(v,Heuristics):v=v.fn
   if isinstance(v,Autotuner):yield name+'.'+k,v
def settings(save=False):
 path=Path(os.environ['TMP2'])/'qkernels.json'
 if save:
  vals={k:str(t.best_config)for k,t in tuners() if hasattr(t,'best_config')}
  path.write_text(json.dumps(vals,indent=2))
  print('saved kernels',len(vals))
 elif path.exists():
  vals=json.loads(path.read_text())
  for k,t in tuners():
   if k not in vals:continue
   options=[o for o in t.configs if str(o)==vals[k]]
   if options:t.configs=options[:1]
