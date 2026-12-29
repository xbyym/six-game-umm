import umm_swan
from video_core import *
from codec import *
import cv2
cv2.setNumThreads(1)
folder=out/'weights'
def init():
 torch.manual_seed(913);net=LancePrefix()
 pars={k:v for k,v in net.named_parameters()if v.requires_grad}
 weight=Path('/mnt/data/cuts/weights/cut.safetensors')
 resume=0
 if (folder/'clap.safetensors').exists():
  weight=folder/'clap.safetensors'
  with safe_open(str(weight),framework='pt')as st:resume=int(st.metadata()['step'])
 lora=load_file(str(weight))
 assert set(pars)==set(lora)
 net.load_state_dict(lora,strict=False)
 print('LoRA',sum(p.numel()for p in pars.values()),weight,resume,time.ctime(),flush=True)
 net.cuda()
 return net,pars,resume
def save(pars,j):
 save_file({k:v.detach().cpu()for k,v in pars.items()},folder/'tmp.safetensors',metadata={'step':str(j)})
 (folder/'tmp.safetensors').replace(folder/'clap.safetensors')
from metrics import score,aggregate
def latents():
 s,y=torch.load(R/'ref.pt',weights_only=True)
 c=torch.load(R/'cond.pt',weights_only=True)
 return s.cuda().float().repeat_interleave(2,0),y[:,1:].cuda().float(),c.cuda().float()
@torch.no_grad()
def assess(net,vae,arr,ids,j,key):
 net.eval();s,y,c=arr
 raw=[]
 for i in ids:
  sl=slice(2*i,2*i+2)
  x=s[sl,1:];f=s[sl,:1]
  v=x-net(f,c[sl],x,torch.ones(2,device='cuda'))
  rgb=decode(vae,torch.cat((f,v),1))[:,1:].cpu().numpy()
  np.save(R/f'out{i}.npy',rgb)
  info=load(i);raw.extend(score(i,rgb,info['rgb'],info['ids']))
 d=aggregate(raw)
 print('eval',j,key,d, time.ctime(),flush=True)
 umm_swan.log(j, d, f'Eval/{key}')
 (out/(key+'.json')).write_text(json.dumps(raw,indent=1))
 with (out/'lance.jsonl').open('a') as file:print(json.dumps(dict(step=j,key=key,stat=d)),file=file)
 net.train()
 return d
def strong(d):
 s=d['train']
 return s['ok']==1 and s['psnr']>=28 and s['fg']<.072 and s['right']==1
def train():
 assert (R/'pass').exists()
 net,pars,resume=init()
 vae=codec()
 while not (R/'cond.pt').exists():time.sleep(1)
 arr=latents();s,y,c=arr
 opt=torch.optim.AdamW(pars.values(),lr=1e-4,fused=True,weight_decay=.01)
 umm_swan.start('Lance-clap-lance', dict(architecture='Lance',dataset='clap',batch=2,peak_lr=1.6e-4,start=resume))
 rng=np.random.default_rng(38+resume);pool=[]
 print('start',time.ctime(),flush=True)
 j=resume
 while True:
  j+=1
  if not pool:pool=rng.permutation(32).tolist()
  a=pool.pop();sl=slice(2*a,2*a+2)
  x=s[sl,1:];f=s[sl,:1]
  z=x+torch.randn_like(x[:1])*.01
  pred=net(f,c[sl],z,torch.ones(2,device='cuda'))
  loss=(pred-(z-y[sl])).square().mean()
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(pars.values(),1,error_if_nonfinite=True)
  opt.param_groups[0]['lr']=1.6e-4*min((j-resume)/25,1)*max(.3,min(400/j,1.))
  opt.step();opt.zero_grad(set_to_none=True)
  if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
  if j<=resume+3 or j%25==0:print(j,round(float(loss),5),round(float(norm),3),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime(),flush=True)
  if j%100==0:
   save(pars,j)
   d=assess(net,vae,arr,[0,1,6,11,14,17,20,21,32,33],j,'quick')
   if strong(d)or (R/'full').exists():
    (R/'full').unlink(missing_ok=True)
    d=assess(net,vae,arr,range(32),j,'train')
    if strong(d):
     (R/'trained').write_text(str(j))
     assess(net,vae,arr,range(32,48),j,'val')
     (R/'done').write_text(str(j))
     break
   if (R/'pause').exists():break
if __name__=='__main__':train()
