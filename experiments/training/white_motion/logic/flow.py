import umm_swan
from video_core import *
from codec import *
import cv2
cv2.setNumThreads(1)
root=R
R=R/'flow'
out=out/'flow'
folder=out/'weights'
def init():
 torch.manual_seed(913);net=LancePrefix()
 pars={k:v for k,v in net.named_parameters()if v.requires_grad}
 weight=Path('/mnt/data/clap/weights/clap.safetensors')
 resume=0
 if (folder/'logic.safetensors').exists():
  weight=folder/'logic.safetensors'
  with safe_open(str(weight),framework='pt')as st:resume=int(st.metadata()['step'])
 lora=load_file(str(weight))
 assert set(pars)==set(lora)
 net.load_state_dict(lora,strict=False)
 print('LoRA',sum(p.numel()for p in pars.values()),weight,resume,time.ctime(),flush=True)
 net.cuda()
 return net,pars,resume
def save(pars,j):
 save_file({k:v.detach().cpu()for k,v in pars.items()},folder/'tmp.safetensors',metadata={'step':str(j)})
 (folder/'tmp.safetensors').replace(folder/'logic.safetensors')
from metrics import score,aggregate
def code(i):return [0,1,2+i%2]
@torch.no_grad()
def assess(net,vae,seq,indices,j,key):
 net.eval();rows=[]
 for i in indices:
  cand=code(i) if key!='final'else [0,1,2,3]
  c=torch.tensor(cand,device='cuda');m=len(c)
  s=seq[i,0:1].expand(m,-1,-1,-1,-1)
  x=s[:,1:];f=s[:,:1]
  y=x
  for tt in [1.,.75,.5,.25]:
   y=y-net(f,c,y,torch.full((m,),tt,device='cuda'))*.25
  v=decode(vae,torch.cat([f,y],1))[:,1:].cpu().numpy()
  v=v if m==4 else v[[0,1,2,2]]
  np.save(R/f'out{i}.npy',v)
  rows+=score(i,v)
 d=aggregate(rows)
 print('eval',j,key,d,time.ctime(),flush=True)
 umm_swan.log(j, d, f'Eval/{key}')
 (out/(key+'.json')).write_text(json.dumps(rows,indent=1))
 with open(out/'lance.jsonl','a')as fp:print(json.dumps(dict(step=j,key=key,metrics=d)),file=fp)
 net.train()
 return d['train']
def strong(s):
 return s['both']==1 and s['psnr']>=26 and s['fg']<.085
def train():
 while not (root/'pass').exists():time.sleep(2)
 net,pars,resume=init();vae=codec()
 seq=torch.load(root/'seq.pt',weights_only=True).cuda().float()
 opt=torch.optim.AdamW(pars.values(),lr=1e-4,fused=True,weight_decay=.01)
 umm_swan.start('Lance-logic-flow', dict(architecture='Lance',dataset='logic',batch=3,peak_lr=7e-5,start=resume))
 rng=np.random.default_rng(451+resume);pool=[]
 j=resume;print('start',time.ctime())
 while True:
  j+=1
  if not pool:pool=rng.permutation(16).tolist()
  i=pool.pop();v=seq[i]
  s=v[0:1].expand(3,-1,-1,-1,-1)
  x=s[:,1:];f=s[:,:1];z=x+torch.randn_like(x[:1])*.01
  # Uniform 4 point quadrature, each state spans a different segment of the flow.
  t=torch.randint(1,5,(3,),device='cuda').float()*.25
  interp=v[:,1:]+(z-v[:,1:])*t[:,None,None,None,None]
  pred=net(f,torch.tensor(code(i),device='cuda'),interp,t)
  loss=(pred-(z-v[:,1:])).square().mean()
  loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(pars.values(),1,error_if_nonfinite=True)
  opt.param_groups[0]['lr']=7.e-5*min((j-resume)/18,1)*max(.35,min(300/(j-resume),1.))
  opt.step();opt.zero_grad(set_to_none=True)
  if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
  if j<=resume+3 or j%25==0:print(j,round(float(loss),5),round(float(norm),3),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime(),flush=True)
  if j%100==0:
   save(pars,j)
   d=assess(net,vae,seq,[0,1,4,7,8,11,14,15,16,22],j,'quick')
   if j==resume+400 or (R/'pause').exists():
    assess(net,vae,seq,range(24),j,'final')
    (R/'done').write_text(str(j));break
   continue
if __name__=='__main__':train()
