"""Additional diagnostic on a fixed item/lever board. Runs after the primary frozen evaluations.
No engine labels or state flags are passed to the two models.
"""
import os,json,torch,time
import torch.distributed as dist
from pathlib import Path
import numpy as np
from world import INDEX,A,NS,F,D,classes
from mixed_data import S,T,TASK,AUX
@torch.no_grad()
def evaluate(model,rank):
 root=S/'report'/'controlled'
 dest=root/(TASK+'.npz')
 sentinel=[dest.exists() if rank==0 else None]
 dist.broadcast_object_list(sentinel,0)
 if sentinel[0]:return
 rows=list(map(json.loads,open(S/'data'/'controlled.jsonl')))
 im=np.load(T/'controlled/boards.npy',mmap_mode='r')
 q=TASK[0]=='q'
 inp=np.asarray([INDEX[(r['game'],r['rule'])]for r in rows])
 idx=np.asarray([r['row']for r in rows])
 assert all(inp[j]==x['ri']for j,x in enumerate(rows))
 river=np.asarray([r['game']==F for r in rows])
 up=A.index('up');interact=A.index('interact')
 outcomes=torch.zeros((len(rows),3),dtype=torch.int32,device='cuda')
 answers=torch.zeros((len(rows),3,NS),dtype=torch.int32,device='cuda') if AUX else None
 bs=int(os.getenv('CONTROL_BATCH','12' if q else '24'))
 begin=time.monotonic()
 for game in [F,D]:
  group=np.flatnonzero(river if game==F else ~river)[rank::6]
  second=up if game==F else interact
  for j in range(0,len(group),bs):
   ids=group[j:j+bs]
   rgb=torch.from_numpy(im[idx[ids]]).cuda()
   ri=torch.from_numpy(inp[ids]).cuda()
   if q:
    for act,act2,off,n in ([(up,-1,0,1)] if game==F else [])+[(interact,second,1,2)]:
     sel=torch.stack([ri,torch.full_like(ri,act),torch.full_like(ri,act2)],dim=1)
     z=model(rgb,sel)
     assert torch.isfinite(z).all()
     outcomes[ids,off:off+n]=z[:,:n].argmax(-1).int()
     if AUX:answers[ids,off:off+n]=(model.state_logits[:,:n]>0).int()
   else:
    y=model(rgb,ri,states=AUX)
    z=y[0] if AUX else y
    assert torch.isfinite(z).all()
    k=[up,interact,6+6*interact+second]
    outcomes[ids]=z[:,k].argmax(-1).int()
    if AUX:answers[ids]=(y[1][:,k]>0).int()
  if not rank:print('fixed board diagnostic',TASK,game,len(group),round(time.monotonic()-begin,1),flush=True)
 dist.all_reduce(outcomes)
 outcomes[~river,0]=-100
 if AUX:
  dist.all_reduce(answers);answers[~river,0]=-100
  if q:model.state_logits=None
 if not rank:
  root.mkdir(exist_ok=True,parents=True)
  f=dest.with_suffix('.tmp')
  with open(f,'wb')as stream:np.savez_compressed(stream,events=outcomes.cpu().numpy(),**({'states':answers.cpu().numpy()}if AUX else {}))
  f.replace(dest)
 dist.barrier()
