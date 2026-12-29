import umm_swan
from video_core import *
from video_metrics import *
import sys
tag=sys.argv[1];gate(tag)
single=os.getenv('SINGLE')=='1';run='one' if single else tag
steps=1 if single else 6
loc=R/('run_'+run);loc.mkdir(exist_ok=True)
lpath=Path('/mnt/data/follow/storage')/('lance_'+run)
lpath.mkdir(exist_ok=True)
def init():
 torch.manual_seed(527)
 print('load native weights',time.ctime(),flush=True)
 net=LancePrefix()
 pars={k:v for k,v in net.named_parameters()if v.requires_grad}
 assert len(pars)==504
 resume=0
 weight=Path(os.getenv('INITIAL','../real/lance_anchor/adapter.safetensors'))
 if (lpath/'latest.safetensors').exists():
  weight=lpath/'latest.safetensors'
  with safe_open(str(weight),framework='pt')as st:resume=int(st.metadata()['step'])
 lora=load_file(str(weight))
 assert set(pars)==set(lora)
 net.load_state_dict(lora,strict=False)
 print('LoRA',sum(p.numel()for p in pars.values()),weight,resume,time.ctime(),flush=True)
 net.cuda()
 return net,pars,resume
def save(pars,j):
 save_file({k:v.detach().cpu()for k,v in pars.items()},lpath/'new.tmp',metadata={'step':str(j),'mask_run':tag,'sigma':str(run_config())})
 (lpath/'new.tmp').replace(lpath/'latest.safetensors')
def train():
 net,pars,resume=init()
 vae=codec()
 opt=torch.optim.AdamW(pars.values(),lr=1e-4,weight_decay=.01,fused=True)
 umm_swan.start('Lance-follow-train_video', dict(architecture='Lance',dataset='follow',run=run,sampling_steps=steps))
 while not (R/('lance_'+tag)/'train.pt').exists():time.sleep(3)
 f,c,static,z=batch_data(tag,'train')
 print('train',len(f),time.ctime(),flush=True)
 g=torch.Generator().manual_seed(133+resume)
 ids=[];m=int(os.getenv('PAIR','2'))
 lr=float(os.getenv('BASE_LR','.00014'))
 checks=0
 if not resume:assess(net,vae,tag,'train',loc,0,limit=12,steps=steps)
 avg=0
 j=resume
 while True:
  j+=1
  if len(ids)<m:ids+=torch.randperm(len(f)//3,generator=g).tolist()
  keys=ids[:m];del ids[:m]
  sel=torch.tensor([3*k+t for k in keys for t in range(3)],device='cuda')
  y=z[sel];a=static[sel];ctx=f[sel];cond=c[sel]
  # Matched times and noise across camera variants. Only the condition differs.
  noise=torch.randn_like(a[::3]).repeat_interleave(3,0)
  z0=initial(a,noise)
  t=torch.ones(len(sel),device='cuda') if single else torch.rand(m,device='cuda').repeat_interleave(3)
  x=torch.lerp(y,z0,t[:,None,None,None,None])
  pred=net(ctx,cond,x,t)
  loss=(pred.float()-(z0-y)).square().mean()
  loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(pars.values(),1,error_if_nonfinite=True)
  if j==resume+1:print('grad',sum(p.grad is not None for p in pars.values()),time.ctime())
  opt.param_groups[0]['lr']=lr*min(1.,(j-resume)/35)*max(.28,min(1.,800/j))
  opt.step();opt.zero_grad(set_to_none=True)
  if j<=3 or j%10==0:umm_swan.train(j, loss, opt, grad)
  avg+=float(loss)
  if j%25==0 or j-resume<=3:print(j,round(float(loss),5),round(float(grad),4),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime(),flush=True)
  if j%100==0:
   save(pars,j);print('avg',j,avg/100,time.ctime());avg=0
   a=assess(net,vae,tag,'train',loc,j,limit=12,steps=steps)
   if single and j%200==0:assess(net,vae,tag,'dev',loc,j,limit=8,steps=steps)
   if strong(a) or (loc/'check_full').exists():
    (loc/'check_full').unlink(missing_ok=True)
    b=assess(net,vae,tag,'train',loc,j,steps=steps)
    if strong(b):
     print('TRAIN FIT VERIFIED',j,time.ctime(),flush=True)
     (loc/'verified').write_text(str(j))
     break
   if (loc/'reload').exists():break
if __name__=='__main__':train()
