import umm_swan
from vid4 import *
from copy import deepcopy
import sys
from pathlib import Path
import os
torch.manual_seed(1731)
torch.cuda.set_per_process_memory_fraction(float(os.getenv('FRACTION','.115')))
code,step,tag=sys.argv[1:4];N=int(sys.argv[4]);B=int(sys.argv[5])
loc=Path(tag);loc.mkdir(exist_ok=True)
dest=root/tag;dest.mkdir(exist_ok=True)
print('start',code,step,N,B,time.ctime())
if code=='wide':
 from widevideo import AllAngles as Flight
data=Flight(root/code/f'latent{step}')
net=VideoDiT().cuda()
if os.getenv("PREGEN"):
 net.load_state_dict(torch.load(os.environ["PREGEN"],map_location="cuda",weights_only=True)["ema"])
 print("resuming generator",os.environ["PREGEN"])
ema=deepcopy(net).requires_grad_(False).eval()
print('generator params, noise',net.noise,sum(p.numel()for p in net.parameters()))
lr=float(os.getenv('LRG','.0003'))
opt=torch.optim.AdamW(net.parameters(),lr,betas=(.9,.98),fused=True)
umm_swan.start('DiT-flight80-clean', dict(architecture='DiT',dataset='flight80',steps=N,batch=B,learning_rate=lr))
@torch.no_grad()
def draw(ix,mode='normal',steps=14):
 return torch.cat([sample(ema,data,sub,mode,steps=steps) for sub in ix.split(B)])
@torch.no_grad()
def save(j):
 torch.save({'ema':ema.state_dict(),'step':j,'source':code,'features':step,'noise':net.noise,'patch':4},loc/'ema.tmp')
 os.replace(loc/'ema.tmp',loc/'ema.pt')
@torch.no_grad()
def evaluate(j,final):
 small=data.te[::11]
 goal=data.images[small,1:];first=data.images[small,:1]
 pred=draw(small,steps=6)
 err=(pred-goal).abs().mean().item()*255
 if j==100:print('copy MAE',float((first-goal).abs().mean())*255)
 print('check',j,round(err,3),'MAE',round(time.time()-start,1),time.ctime())
 umm_swan.log(j, dict(mae=err))
 np.save(dest/'preview.npy',torch.cat([goal,pred],1).mul(255).round().byte().cpu().numpy())
 if j%500==0 or final:save(j)
 if not final:return
 for kind in ('normal','time_mean'):
  ids=torch.cat([data.te,data.dev]);pred=torch.zeros_like(data.images[:,1:]);pred[ids]=draw(ids,kind,steps=10)
  np.save(dest/(kind+'.npy'),pred[:480].mul(255.).round().byte().cpu().numpy())
  if hasattr(data,'angles'):
   small=draw(data.angles,kind,steps=10)
   np.save(dest/(kind+'_3deg.npy'),small.mul(255.).round().byte().cpu().numpy())
  print('done',kind,round(time.time()-start,1))
start=time.time()
for j in range(1,N+1):
 ii=data.tr[torch.randint(len(data.tr),(B,),device='cuda')]
 sel=torch.arange(0,T,3,device="cuda")+torch.randint(0,3,(),device="cuda")
 v=data.goal[ii[:,None],sel[None]]
 x=torch.randn_like(v)*net.noise;t=torch.rand((B,),device='cuda')
 xt=x+(v-x)*t[:,None,None,None]
 opt.zero_grad(set_to_none=True)
 opt.param_groups[0]['lr']=lr*min(1,j/100)*(.1+.9*min(1.,(N-j)/(.32*N)))
 with torch.autocast('cuda',dtype=torch.bfloat16):
  yp=net(xt,t,data.first[ii],data.cond[ii[:,None],sel[None]],sel)
 loss=F.mse_loss(yp,v);loss.backward()
 torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, None)
 with torch.no_grad():
  torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.008,2./(j+1)))
 if j in (1,10,50) or j%100==0:
  print('train',j,round(loss.item(),5),round(time.time()-start,2),round(torch.cuda.max_memory_reserved()/1e9,2))
 if j%100==0 or j==N:evaluate(j,j==N)
