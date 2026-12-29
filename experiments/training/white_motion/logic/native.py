import umm_swan
from net256 import *
from codec import *
from native_data import *
import cv2
cv2.setNumThreads(1)
torch.manual_seed(9527)
model=LancePrefix()
params={k:v for k,v in model.named_parameters()if v.requires_grad}
lora=load_file(str(R/'native/init.safetensors'))
assert set(lora)==set(params)
model.load_state_dict(lora,strict=False);model.cuda()
vae=codec();print('ready',time.ctime())
clips=[targets(i)for i in focus]
seq=torch.stack([encode(vae,np.concatenate([x[:,:1],x],axis=1)).float() for x in clips])
tokens=torch.tensor([[0,1,2+i%2]for i in focus],device='cuda')
opt=torch.optim.AdamW(params.values(),lr=.0001,fused=True)
umm_swan.start('Lance-logic-native', dict(architecture='Lance',dataset='logic',steps=1200,peak_lr=1e-4))
@torch.no_grad()
def assess(j):
 model.eval();rows=[]
 for n,i in enumerate(focus):
  s=seq[n,0:1].expand(3,-1,-1,-1,-1)
  x=s[:,1:];f=s[:,:1]
  y=x-model(f,tokens[n],x,torch.ones(3,device='cuda'))
  rgb=decode(vae,torch.cat([f,y],1))[:,1:].cpu().numpy()
  np.save(R/f'native/{i}_{j}.npy',rgb)
  for a in range(3):rows.append(check(i,a,clips[n],rgb))
 print('eval',j,[(x['i'],x['goal'],x['psnr'],x['active'],x['corr'])for x in rows],time.ctime(),flush=True)
 umm_swan.log(j, {k:sum(r[k] for r in rows)/len(rows) for k in ('psnr','active','corr')} if rows else {})
 (out/f'native/eval{j}.json').write_text(json.dumps(rows,indent=1))
 save_file({k:v.detach().cpu()for k,v in params.items()},out/'native'/'adapter.safetensors',metadata={'step':str(j)})
 model.train();return rows
print('start',time.ctime())
for j in range(1,1201):
 n=j%len(focus)
 opt.zero_grad(set_to_none=True)
 s=seq[n,0:1].expand(3,-1,-1,-1,-1)
 x=s[:,1:];f=s[:,:1];z=x+torch.randn_like(x[:1])*.005
 pred=model(f,tokens[n],z,torch.ones(3,device='cuda'))
 loss=(pred-(z-seq[n,:,1:])).square().mean()
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(params.values(),1,error_if_nonfinite=True)
 opt.param_groups[0]['lr']=1.e-4*min(j/18,1)*max(.20,min(1.,180/j))
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j<3 or j%25==0:print(j,round(float(loss),4),round(float(norm),3),torch.cuda.max_memory_allocated()/1e9,time.ctime())
 if j%100==0:
  rows=assess(j)
  if min(x['psnr']for x in rows)>27 and min(x['corr']for x in rows if x['goal']>0)>.88:break
  if (R/'native/stop').exists():break
(R/'native/done').write_text(str(j))
