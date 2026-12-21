"""Cache frozen observations on training inputs. Shared event positions indexed by the two actions only."""
from conditioning import *
from featspec import arrays,create
import flatdisk
from latents import training
from collections import defaultdict
import torch.distributed as dist
from datetime import timedelta
def u16(t):return t.contiguous().cpu().view(torch.int16).numpy()
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(2)
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=90))
 task=TASK
 assert task in ('u','us','q','qs')
 q=task[0]=='q'
 kinds=['q27'] if q else ['native','projected']
 origin=T/'features';folder=origin/task
 link=json.loads((S/task/'done.json').read_text())
 ck=S/task/('best/adapter_model.safetensors' if q else 'best.pt')
 spec=dict(task=task,selected=link['selected'],ck_mtime=ck.stat().st_mtime_ns,info=json.loads((origin/'info.json').read_text()))
 if not rank:
  create(task)
  if (folder/'metadata.json').exists():assert json.loads((folder/'metadata.json').read_text())==spec
  else:savejson(spec,folder/'metadata.json')
 dist.barrier()
 cache={k:arrays(task,k,'r+')for k in kinds}
 vix=np.load(origin/'vix.npy');pix=np.load(origin/'pix.npy')
 jobs=np.load(origin/'jobs.npy')
 vid=np.array(jobs[:,0]);rows=training()
 vi,first=np.unique(vid,return_index=True)
 assert np.array_equal(vi,np.arange(len(vix)))
 groups=defaultdict(list)
 for i,(v,a,b) in enumerate(jobs):groups[v].append(i)
 items=pix if q else vix
 unit=np.array_split(np.arange(len(items)),6)[rank]
 valid=np.logical_and.reduce([done[unit].astype(bool)for _,_,done in cache.values()])
 unit=unit[~valid];start=time.time()
 net=restore_source()
 bs=int(os.getenv('CACHE_BATCH','14' if q else '24'))
 print('source',task,'rank',rank,len(unit),'unique inputs',time.ctime(),flush=True)
 direct=os.getenv('DIRECT_FEATURES','1')=='1'
 if direct:
  writers={k:flatdisk.Writer(v)for k,(v,e,d)in cache.items()}
  host={k:flatdisk.pinned((bs,*v.shape[1:]))for k,(v,e,d)in cache.items()}
  if not rank:print('direct row writes enabled',bs,flush=True)
 def commit(k,vis,vs,idx,es,bid,check):
  v,e,d=cache[k]
  if direct:writers[k](vis,vs)
  else:v[vis]=vs
  e[idx]=es
  if check:
   # Check complete contents on disk before setting the validity flag.
   assert np.array_equal(v[vis],vs) and np.array_equal(e[idx],es)
  d[bid]=1
 def read(r):return getframe(r,0)
 with ThreadPoolExecutor(4)as pool,ThreadPoolExecutor(2)as saver:
  pending=[];saving=[]
  for j in range(0,len(unit),bs):
   bid=unit[j:j+bs];rs=[rows[s]for s in items[bid]]
   if not pending:pending=[pool.submit(read,r)for r in rs]
   rgb=torch.from_numpy(np.stack([f.result()for f in pending])).cuda()
   pending=[pool.submit(read,rows[ii])for ii in items[unit[j+bs:j+2*bs]]]
   inp=prompt(rs)
   zs,logits=features(net,inp,rgb,collect=kinds,all_actions=not q,verify=j==0)
   assert torch.isfinite(logits).all()
   if q:
    ids=bid;sel=np.where(bid==first[vid[bid]])[0];vis=vid[bid[sel]]
   else:
    vis=bid;ids=np.concatenate([np.array(groups[i])for i in bid])
    rid=torch.tensor(np.searchsorted(bid,vid[ids]),device='cuda')[:,None]
    eq=torch.as_tensor(jobs[ids,1:],device='cuda',dtype=torch.long)
   if j==0 and not q:
    sub,ans=features(net,inp,rgb,collect=kinds,verify=True)
    ab=torch.stack([inp[:,1],6+6*inp[:,1]+inp[:,2]],1)
    ix=torch.arange(len(bid),device='cuda')[:,None]
    assert torch.equal(ans,logits[ix,ab])
    for k in kinds:
     axis=3 if k=='native' else 2
     whole=zs[k].transpose(1,axis);short=sub[k].transpose(1,axis)
     assert torch.equal(whole[:,:529],short[:,:529])
     assert torch.equal(whole[ix,529+ab],short[:,529:])
    del sub,ans,whole,short
    if not rank:print('verified SDPA, post-RoPE KV, 2 events, 529 vision, 36 layers, paired projection',flush=True)
   for job in saving:job.result()
   saving=[]
   for k,z in zs.items():
    if j==0 or j%(bs*50)==0:assert z.isfinite().all()
    axis=3 if k=='native'else 2
    if q:
     vs=z[torch.as_tensor(sel,device='cuda'),:,:400];es=z[:,:,400:]
    else:
     vs=z.narrow(axis,0,529);es=z.transpose(1,axis)[rid,529+eq].transpose(1,axis)
    if direct:
     tile=host[k][:len(vs)]
     tile.copy_(vs.contiguous(),non_blocking=False)
     v=tile.view(torch.int16).numpy()
    else:v=u16(vs)
    e=u16(es)
    assert (v.view('uint16')&0x7f80!=0x7f80).all() if j==0 else True
    saving.append(saver.submit(commit,k,vis,v,ids,e,bid,j==0 or j%(bs*150)==0))
   if not rank and j%(bs*30)==0:print(time.ctime(),j,len(unit),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
  for job in saving:job.result()
 if direct:
  for writer in writers.values():writer.close()
 for v,e,d in cache.values():e.flush();d.flush()
 dist.barrier()
 if not rank:
  for k,(v,e,d)in cache.items():
   assert d.all()
   # Re-read a deterministic stratified sample of complete vectors.
   for a in (v,e):
    for ix in np.linspace(0,len(a)-1,29,dtype=int):
     tile=a[ix]
     assert not ((tile&0x7f80)==0x7f80).any() and np.all(np.any(tile.reshape(36,-1),1)),(k,ix)
  savejson(dict(**spec,seconds=time.time()-start),folder/'ready.json')
  print('complete',task,time.ctime(),flush=True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
