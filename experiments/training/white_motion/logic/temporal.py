import umm_swan
from pathlib import Path
src=Path('training.py').read_text().split('opt=torch.optim.AdamW')[0]
src=src[:src.index('net=get_peft_model')]+"""from peft import PeftModel
net=PeftModel.from_pretrained(core,str(out/'weights'/'qwen'),is_trainable=True).cuda()
"""+src[src.index('base=net.get_base_model'):]
src=src.replace('tokens(*c[1:],style)for c in cases','tokens(*c[1:],style[k]if isinstance(style,list)else style)for k,c in enumerate(cases)')
exec(src)
from sequence import journal as prompt
opt=torch.optim.AdamW(pars,lr=1e-4,fused=True)
umm_swan.start('Qwen3.5-4B-logic-temporal', dict(architecture='Qwen3.5-4B',dataset='logic',steps=600,peak_lr=6e-5))
test=chosen([2,11,16,21]);dev=chosen([0,1])[::2];dev=chosen([0,1])[:80]+chosen([0,1])[120:]
# Synchronise all textual variants and images. No candidate or target is fed during evaluation.
for j in range(1,601):
 batch=[train[i]for i in rng.integers(len(train),size=16)]
 styles=[int(rng.choice([0,4,5,5,5,11,20,30,40,50,120,130,111,2020,2030]))for _ in batch]
 styles=[s+int(rng.integers(0,6)) if s>=20 else s for s in styles]
 y=torch.tensor([target(c)for c in batch],device='cuda')
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=run(batch,y[:,:-1],styles);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
 loss.backward()
 torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
 opt.param_groups[0]['lr']=6e-5*min(j/18,1)*max(.32,min(200/j,1))
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, None)
 if j<4 or j%25==0:print(j,loss.item(),time.ctime())
 if j%100==0:
  a,_=evaluate(dev,'series_dev',j,5)
  b,_=evaluate(dev,'mix_dev',j,23)
  net.save_pretrained(out/'weights'/'timeline',save_embedding_layers=False)
  if (a[3]>=.99 and b[3]>=.98) or j==600:
   for name,s in [('joint2',5),('mix2',23),('basic2',0),('phrasing',10),('foreign',1023),('irrelevant',223)]:evaluate(test,name,j,s)
   full=chosen(range(24))
   evaluate(full,'timeline_all',j,5)
   break
dist.destroy_process_group()
