import umm_swan
from video_core import *
from codec import *
import cv2
cv2.setNumThreads(1)
folder=out/'weights'
def init():
 torch.manual_seed(913);net=LancePrefix()
 pars={k:v for k,v in net.named_parameters()if v.requires_grad}
 weight=Path('../follow/archive/lance_one_1200.safetensors')
 resume=0
 if (folder/'cut.safetensors').exists():
  weight=folder/'cut.safetensors'
  with safe_open(str(weight),framework='pt')as st:resume=int(st.metadata()['step'])
 lora=load_file(str(weight))
 assert set(pars)==set(lora)
 net.load_state_dict(lora,strict=False)
 print('LoRA',sum(p.numel()for p in pars.values()),weight,resume,time.ctime(),flush=True)
 net.cuda()
 return net,pars,resume
def save(pars,j):
 save_file({k:v.detach().cpu()for k,v in pars.items()},folder/'tmp.safetensors',metadata={'step':str(j)})
 (folder/'tmp.safetensors').replace(folder/'cut.safetensors')
def compare(y,p,mask):
 # Only the four future frames. Per-clip averages before combining camera conditions.
 a=abs((p.astype('f')-y.astype('f'))/255.)
 mse=(a*a).mean(axis=(1,2,3,4))
 mae=a.mean(-1)
 fmae=(mae*mask).sum((1,2,3))/mask.sum((1,2,3)).clip(1)
 return np.stack((mse,-10*np.log10(mse.clip(1e-8)),mae.mean((1,2,3)),fmae),1)
tr=[i for i,r in enumerate(rows)if r['train']]
va=[i for i,r in enumerate(rows)if not r['train']]
def batch(ids):
 idx=torch.tensor(ids,device='cuda')
 return first[idx],cond[idx],still[idx],target[idx]
def prep():
 global first,cond,still,target,images,masks
 first,still,target=[a.cuda().float()for a in torch.load(R/'ref.pt',weights_only=True)]
 cond=torch.load(R/'cond.pt',weights_only=True).cuda().float()
 images=np.stack([get(n)['images']for n in names])
 m=np.load(out/'instance_masks.npz')['labels'].any(axis=2).astype('uint8')
 masks=np.array([[cv2.resize(x,(192,320),interpolation=0)for x in g]for g in m])
@torch.no_grad()
def assess(net,vae,subset,j,quick=False,tag='train'):
 net.eval()
 tt=[2,7,12]if quick else list(range(15))
 ids=np.array([i*15+t for i in subset for t in tt])
 yy=[];ref=[]
 for k in range(0,len(ids),12):
  a=ids[k:k+12];f,c,x,z=batch(a)
  s=x-net(f,c,x,torch.ones(len(f),device='cuda'))
  def dec(y):return decode(vae,torch.cat((f,y),1))[:,1:].cpu().numpy()
  yy.append(dec(s));ref.append(dec(z))
 y=np.concatenate(yy);v=np.concatenate(ref)
 idx=ids//15;offset=ids%15
 rgb=images[idx[:,None],offset[:,None]*4+np.arange(4)]
 m=(masks[idx[:,None],offset[:,None]*4+np.arange(4)]|masks[idx,:1]).astype(bool)
 init=np.broadcast_to(images[idx,:1],rgb.shape)
 swap=np.roll(y.reshape(len(subset),len(tt),4,320,192,3),max(1,len(tt)//2),axis=1).reshape(y.shape)
 tab={key:compare(rgb,x,m) for key,x in [('pred',y),('vae',v),('copy',init),('swap',swap)]}
 def scores(sel):
  stat={k:u[sel].mean(0).tolist()for k,u in tab.items()}
  def recover(i):
   baseline=stat['copy'][i];return round((baseline-stat['pred'][i])/max(1e-7,baseline-stat['vae'][i]),4)
  return dict(psnr=round(stat['pred'][1],3),mse_recovery=recover(0),fg_recovery=recover(3),control=round(1-stat['pred'][0]/stat['swap'][0],4),scores=stat)
 report=dict(step=j,group=tag,quick=quick,person=scores(idx<24),object=scores(idx>=24))
 print(j,tag,quick,[(k,*(report[k][u] for u in ['psnr','mse_recovery','fg_recovery','control']))for k in ['person','object']],time.ctime(),flush=True)
 with (out/'lance.jsonl').open('a')as file:print(json.dumps(report),file=file)
 umm_swan.log(j, report, f'Eval/{tag}/'+('quick' if quick else 'full'))
 if not quick:
  np.savez(out/f'{tag}_stats.npz',idx=idx,offset=offset,**tab)
  for i in subset:np.save(R/(names[i]+'.lance.npy'),y[idx==i].reshape(60,320,192,3))
 else:
  strip=np.hstack([np.vstack([rgb[k,2],y[k,2]]) for k in [1,17,28,44,55,59,64,70]])
  cv2.imwrite(str(R/'quick.jpg'),strip[:,:,::-1])
 net.train()
 return report
def strong(report):
 return all(t['psnr']>25 and t['mse_recovery']>.76 and t['fg_recovery']>.65 and t['control']>.40 for t in (report['person'],report['object']))
