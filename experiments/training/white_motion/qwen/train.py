import umm_swan
from batch import *
torch.manual_seed(31415)
torch.set_float32_matmul_precision('high')
layer,rope=torch.load(cache/'layer.pt',map_location='cuda',weights_only=False)
layer=layer.train().float().requires_grad_(True)
data=[load(i) for i in range(6)]
inp=[make_inputs(data,v,rope) for v in range(3)]
print('Qwen3.5-4B last block',sum(p.numel() for p in layer.parameters()),inp[0][0].shape,flush=True)
outdir=Path(os.getenv('RUN','run1'));outdir.mkdir(exist_ok=True)
steps=int(os.getenv('STEPS','600'))
lr=float(os.getenv('LR','0.00015'))
opt=torch.optim.AdamW(layer.parameters(),lr=lr,fused=True,weight_decay=.01)
umm_swan.start('Qwen3.5-4B-qwen-train', dict(architecture='Qwen3.5-4B',dataset='qwen',steps=steps,learning_rate=lr,grid=40,run=outdir.name))
goal,mov=labels();train=idx.cuda()%4!=2
gt=goal[1:]>=.5
y=goal[1:][train]
def summary(a):
 return [round(float(v.nanmean())*100,2) for v in (a[train],a[~train],a[~train][:,mov],*[b[:,m] for b,m in zip(a[~train].split(ks,dim=1),mov.split(ks))])]
print('copy',summary(iou((goal[:1]>=.5).expand_as(gt),gt)))
@torch.no_grad()
def assess(step):
 rows=[]
 for v in range(3):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=forward(layer,inp[v])
  pred,a=score(z,gt,mov)
  rows.append(summary(a))
  np.savez_compressed(outdir/f'pred{v}.npz',ids=np.stack([((p.short()*torch.arange(1,k+1,device='cuda')[:,None]).amax(1)).view(T,40,40).byte().cpu().numpy() for p,k in zip(pred.split(ks,dim=1),ks)]),step=step)
 print('eval',step,rows,flush=True)
 umm_swan.log(step, {f'prompt_{i}':dict(train=r[0],test=r[1],moving=r[2],objects=r[3:]) for i,r in enumerate(rows)}, 'IoU_pct')
 with open(outdir/'history.jsonl','a') as f:print(json.dumps(dict(step=step,metrics=rows)),file=f)
assess(0)
st=time.monotonic()
for j in range(1,steps+1):
 opt.zero_grad(set_to_none=True)
 opt.param_groups[0]['lr']=lr*min(1.,j/12)*(.1+.9*min(1.,(steps-j)/(.25*steps)))
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=forward(layer,inp[0])[train]
 p=z.sigmoid()
 dice=1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)
 loss=F.binary_cross_entropy_with_logits(z,y)+dice.mean()
 loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, norm)
 if j in (1,5,10)or j%25==0:print(j,round(float(loss),6),round(float(norm),4),round(time.monotonic()-st,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
 if j%100==0 or j==steps:assess(j)
torch.save({k:w.bfloat16().cpu() for k,w in layer.state_dict().items()},outdir/'last.pt')
