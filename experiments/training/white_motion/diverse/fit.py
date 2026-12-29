import umm_swan
from problem import *
torch.manual_seed(31415)
torch.set_float32_matmul_precision('high')
mode=int(sys.argv[1]);steps=int(os.getenv('N','2000'))
bs=int(os.getenv('BS','12'))
name=['diverse','limited'][mode]
folder=Path(name);folder.mkdir(exist_ok=True)
cache=root/name;cache.mkdir(exist_ok=True)
print(name,time.ctime(),'steps',steps,'batch',bs)
pool=splits()[mode]
print('Pairs',len(pool),'motions',len(set(x for x,_ in pool)))
(folder/'pairs.json').write_text(json.dumps(pool))
layer,rope=model()
bank=Bank(rope)
opt=torch.optim.AdamW(layer.parameters(),lr=1.5e-4,weight_decay=.01,fused=True)
umm_swan.start('Qwen3.5-4B-diverse-fit', dict(architecture='Qwen3.5-4B',dataset='diverse',steps=steps,batch=bs,mode=mode,learning_rate=0.00015))
ix=bank.index([(x,v,x)for x,v in pool])
ev=evalsets()
training_sel=torch.randint(len(ix),(steps,bs),device='cuda')
for tag in ['seen','combo','novel','c_seen','c_new','orig']:
 ii=bank.index(ev[tag])[:,1]
 base=bank.goal[ii,:1]>=.5
 target=bank.goal[ii][:,bank.test+1]>=.5
 print('copy',tag,float(iou(base,target).masked_fill(~bank.mov[ii,None],torch.nan).nanmean()))
@torch.no_grad()
def evaluate(j,full=False):
 layer.eval()
 if full:
  # Re-evaluate all prompt conditions once, reuse identical blank-prompt predictions.
  plan=ev
 else:
  plan={k:(a[::max(1,len(a)//24)][:24] if len(a)>24 else a) for k,a in ev.items()if k in ['orig','orig_rewrite','c_new','c_seen','seen','combo','novel']}
 keys=list(dict.fromkeys((x,v)for a in plan.values()for x,v,_ in a))
 keys_ix={k:i for i,k in enumerate(keys)}
 grouped=torch.tensor([bank.idx[k]for k in keys],device='cuda')
 pred=torch.cat([ids(bank.fwd(layer,x))[:,bank.test]for x in grouped.split(24)])
 rows={}
 for k,a in plan.items():
  r=torch.tensor([keys_ix[x,v]for x,v,_ in a],device='cuda')
  tar=bank.index(a)[:,1]
  scores=[]
  for sub,t in zip(r.split(48),tar.split(48)):
   gt=bank.goal[t[:,None],bank.test[None]+1]>=.5
   z=iou(masks(pred[sub]),gt).masked_fill(~bank.mov[t,None],torch.nan)
   scores.append(z)
  rows[k]=round(float(torch.cat(scores).nanmean())*100,3)
 if full:
  np.savez_compressed(cache/f'step{j}.npz',pred=pred.reshape(len(pred),18,40,40).cpu().numpy(),key=np.array([x+'#'+str(v)for x,v in keys]))
 print('EVAL',j,rows,'secs',round(time.monotonic()-start,1),'GB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
 umm_swan.log(j, rows, 'IoU_pct/full' if full else 'IoU_pct/quick')
 with open(folder/'history.jsonl','a')as f:print(json.dumps(dict(step=j,full=full,data=rows)),file=f)
 layer.train()
start=time.monotonic()
for j in range(1,steps+1):
 opt.zero_grad(set_to_none=True)
 l=1.5e-4*min(1,j/40)*(.08+.92*min(1,(steps-j)/(steps*.30)))
 opt.param_groups[0]['lr']=l
 a,t=ix[training_sel[j-1]].unbind(1)
 z=bank.fwd(layer,a)[:,bank.train]
 y=bank.goal[t[:,None],bank.train[None]+1].float()
 p=z.sigmoid()
 loss=F.binary_cross_entropy_with_logits(z,y)+(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)).mean()
 loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j in [1,5,10]or j%50==0:print(j,round(float(loss),5),round(float(norm),4),round(time.monotonic()-start,2),flush=True)
 if j%100==0:evaluate(j,j in (600,steps))
 if j in (600,steps):
  torch.save(layer.state_dict(),cache/f'layer{j}.pt')
 if j==steps:
  torch.save({k:w.cpu()for k,w in layer.state_dict().items()},folder/'last.pt')
