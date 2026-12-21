import os,time,json,sys,math
import torch
from encode import codec,encode,holds,getframe,manifest
from wan_full import FullClip,conv,norm
import numpy as np
def stats(tag,x,y):
 x,y=x.float(),y.float()
 d=(x-y).abs()
 print(tag,'rms',x.square().mean().sqrt().item(),'mae',d.mean().item(),'max',d.max().item(),'diff',d.square().mean().sqrt().item(),flush=True)
 return float(d.mean())
def timed(fn,count=3):
 ans=fn()
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 ticks=[]
 for i in range(count):
  t=time.monotonic();ans=fn();torch.cuda.synchronize()
  ticks.append(time.monotonic()-t)
 print('benchmark',round(float(np.median(ticks)),5),'s',round(torch.cuda.max_memory_allocated()/1e9,3),'GB',flush=True)
 return ans
@torch.inference_mode()
def run():
 torch.cuda.set_per_process_memory_fraction(float(os.getenv('FRACTION','.13')))
 torch.set_num_threads(2)
 b=int(sys.argv[1])if len(sys.argv)>1 else 1
 reps=int(sys.argv[2])if len(sys.argv)>2 else 2
 source=codec(False)
 rs=[r for r in manifest()if r['split']=='val']
 clip=torch.from_numpy(np.stack([np.stack([getframe(dict(clip=r['uid'],block=0),h)for h in range(9)])for r in rs[1::7][:b]])).cuda()
 print('batch',b,clip.shape)
 with torch.autocast('cuda',torch.bfloat16):
  def dec(net,z):
   return net.decode(z.permute(0,4,1,2,3).contiguous().bfloat16())
  print('original encode')
  z=timed(lambda:encode(source,clip),reps)
  print('original decode')
  y=timed(lambda:dec(source,z),reps)
  new=FullClip(source)
  print('full encode')
  z2=timed(lambda:encode(new,clip),reps)
  print('full decode')
  y2=timed(lambda:dec(new,z),reps)
  y3=dec(new,z2)
  mse=stats('latent',z,z2)
  mae=stats('RGB 1..9',y*127.5,y2*127.5)
  mround=stats('round trip',y*127.5,y3*127.5)
  x2=clip.clone();x2[:,5:]=0
  z3=encode(new,x2)
  assert torch.equal(z3[:,:2],z2[:,:2])
  z3=z.clone();z3[:,2]=0
  y4=dec(new,z3)
  assert torch.equal(y4[:,:,:5],y2[:,:,:5])
  print('causality PASS')
  assert mse<.015 and mae<1.0 and mround<1.5
if __name__=='__main__':run()
