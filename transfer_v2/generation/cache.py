"""Offline frozen understanding inference and video target preparation.
Only RGB at time zero + short rule + two actions are encoded by UMM.
Static VAE hold is generated entirely by repeating the observed frame.
"""
from mixed_lance import *
sys.path.insert(0,str(P/"Lance"))
from modeling.vae.wan.vae2_2 import Wan2_2_VAE
import cv2,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
cv2.setNumThreads(1)
out=Path(os.environ['GWORK']);root=Path(os.environ['GCACHE'])
def codec(full=None):
 model=Wan2_2_VAE(vae_pth=str(T/"gen/Wan2.2_VAE.pth"),device='cuda',dtype=BF)
 if full is None:full=os.getenv('WAN_FULL','0')=='1'
 if full:
  from wan_full import FullClip
  return FullClip(model)
 return model
def manifest():
 return list(map(json.loads,open(out/'manifest.jsonl')))
def atomic(obj,f):
 tmp=f.with_suffix('.tmp')
 torch.save(obj,tmp);tmp.replace(f)
