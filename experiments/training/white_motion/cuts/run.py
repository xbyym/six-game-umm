import umm_swan
from lance import *
import lance
if __name__=='__main__':
 assert (R/'pass').is_file()
 net,pars,resume=init();vae=codec()
 while not (R/'cond.pt').exists():time.sleep(1)
 prep()
 print('ready',time.ctime(),flush=True)
 opt=torch.optim.AdamW(pars.values(),lr=1e-4,weight_decay=.01,fused=True)
 umm_swan.start('Lance-cuts-run', dict(architecture='Lance',dataset='cuts',batch=8,peak_lr=1.6e-4,start=resume))
 g=np.random.default_rng(291+resume)
 pool=[];bs=8
 ids=[15*i+k for i in tr for k in range(15)]
 j=resume
 while True:
  j+=1
  if len(pool)<bs:pool+=g.permutation(ids).tolist()
  a=pool[:bs];del pool[:bs]
  f,c,x,y=batch(a)
  z=x+.01*torch.randn_like(x)
  pred=net(f,c,z,torch.ones(bs,device='cuda'))
  loss=(pred-(z-y)).square().mean()
  loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(pars.values(),1,error_if_nonfinite=True)
  opt.param_groups[0]['lr']=1.6e-4*min(1.,(j-resume)/25)*max(.28,min(1.,500/j))
  opt.step();opt.zero_grad(set_to_none=True)
  if j<=3 or j%10==0:umm_swan.train(j, loss, opt, grad)
  if j%25==0 or j-resume<3:print(j,round(float(loss),5),round(float(grad),4),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime(),flush=True)
  if j%100==0:
   save(pars,j)
   result=assess(net,vae,tr,j,True)
   if strong(result) or (R/'full').exists():
    (R/'full').unlink(missing_ok=True)
    result=assess(net,vae,tr,j)
    if strong(result):
     (R/'trained').write_text(str(j))
     print('fit',j,flush=True)
     assess(net,vae,va,j,False,'val')
     from new_pose import variant
     net.eval();variant(net,vae)
     (R/'done').write_text(str(j))
     break
   if (R/'pause').exists():break
