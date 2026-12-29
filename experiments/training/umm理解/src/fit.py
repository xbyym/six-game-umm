import umm_swan
import os,time,random,math,json
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from dataset import Bank
from metrics import *
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
M=ROOT/'metrics';C=ROOT/'checkpoints'
def record(f,obj):
 with (M/f).open('a') as out:print(json.dumps(obj,ensure_ascii=False),file=out,flush=True)
def save(obj,f):
 p=C/(f+'.tmp');torch.save(obj,p);p.replace(C/f)
def fit():
 torch.cuda.set_device(rank);torch.set_num_threads(2)
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
 torch.manual_seed(7131);random.seed(7131);np.random.seed(7131)
 batch=int(os.environ.get('BATCH','40'));epochs=int(os.environ.get('EPOCHS','10'))
 if not rank:progress(f'加载两卡理解训练数据，world={world}，batch={batch}/卡，epochs={epochs}')
 phase=int(os.environ.get('PHASE',1))
 model=Understanding().cuda()
 if phase==2:
  initial=load(C/'phase1/best.pt')
  assert initial['events']==EVENTS
  model.install(initial['state'])
 ddp=DDP(model,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
 params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
 assert all(n.startswith(('layers.','aux.')) and 'gen' not in n and '.fixed.' not in n for n,p in params)
 ds=Bank(['train','val'])
 train=ds.train_ids()
 per=math.ceil(len(train)/(batch*world));steps=per*epochs
 groups=[];lrs=[]
 for match,lr in [(lambda n:n.startswith('layers.'),.00032),(lambda n:n.startswith(('aux.read.','aux.action.')),.00044),(lambda n:n.startswith('aux.') and not n.startswith(('aux.read.','aux.action.')),.00014)]:
  groups.append(dict(params=[p for n,p in params if match(n)],lr=lr));lrs.append(lr)
 assert sum(len(g['params']) for g in groups)==len(params)
 if phase==2:
  lrs=[0.00012,0.00017,0.00006]
  for g,lr in zip(groups,lrs):g['lr']=lr
 opt=torch.optim.AdamW(groups,weight_decay=.01,fused=True)
 schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+1)/65)*(.12+.88*(1+math.cos(math.pi*i/steps))*.5))
 cfg=dict(phase=phase,initial_step=initial['step'] if phase==2 else 15000,seed=7131,batch=batch,world=world,epochs=epochs,steps=steps,per_epoch=per,lrs=lrs,loss='masked multi-label BCE, positive weight 3',trainable=sum(p.numel() for n,p in params),parameters={k:list(v.shape) for k,v in params},n_train=len(ds.ids['train']),n_val=len(ds.ids['val']),train_draws_per_epoch=len(train),base=str(CK),generation_trainable=0,adapters_start=DEPTH,rank=RANK)
 umm_swan.start(f'umm-phase-{phase}', dict(batch_per_gpu=batch,epochs=epochs,steps=steps,phase=phase,seed=7131))
 if not rank:
  savejson(cfg,M/'config.json')
  log('train start',cfg['trainable'],'parameters',per,'steps per epoch')
  progress(f"正式训练 {steps} steps，更新 {cfg['trainable']} 个理解参数，生成侧 0 参数")
 best=-1;beststep=0;step=0
 t0=time.time();t=t0
 torch.manual_seed(884+rank)
 def validate(step,epoch):
  nonlocal best,beststep
  if not rank:
   rows,truth,prob=infer(model,ds,'val')
   thr=thresholds(prob,truth);m=summarize(rows,truth,prob,thr)
   m.update(step=step,epoch=epoch,elapsed=round(time.time()-t0,1),time=time.strftime('%F %T'))
   score=m['score']
   if score>best and step:
    best=score;beststep=step
    save(checkpoint(model,cfg,step,dict(thresholds=thr,validation=m)), 'best.pt')
    savejson(dict(**m,thresholds=thr),M/'best_val.json')
   m.update(best_step=beststep)
   record('validation.jsonl',m);savejson(m,M/'latest_val.json')
   umm_swan.log(step, m, 'Validation')
   msg=f"val step={step}/{steps} exact={m['overall']['exact']:.4f} positive_exact={m['overall']['positive_exact']:.4f} F1={m['overall']['event_f1']:.4f} all6={m['overall']['all6']:.4f} best_step={beststep}"
   log(msg);progress(msg)
   if step==steps:save(checkpoint(model,cfg,step,dict(thresholds=thr,validation=m)),'last.pt')
  dist.barrier()
 validate(0,0)
 lossbuf=torch.zeros(2,device='cuda');nloss=0
 for ep in range(epochs):
  order=train.copy();random.Random(9308+ep).shuffle(order)
  order=order+order[:per*batch*world-len(order)]
  batches=torch.tensor(order,device='cuda').reshape(per,world,batch)[:,rank,:]
  for k,ix in enumerate(batches):
   step+=1;ddp.train();opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',torch.bfloat16):
    logits=ddp(*ds.get(ix))
   target=ds.y[ix];valid=ds.mask[ix,None]
   mat=F.binary_cross_entropy_with_logits(logits,target,pos_weight=logits.new_tensor(3.),reduction='none')
   loss=((mat*valid).sum(-1)/valid.sum(-1)).mean()
   loss.backward()
   grad=torch.nn.utils.clip_grad_norm_([p for _,p in params],1.,error_if_nonfinite=True)
   opt.step();schedule.step()
   lossbuf[0]+=loss.detach();lossbuf[1]+=grad.detach();nloss+=1
   if step==1 or step%10==0 or k+1==per:
    dist.all_reduce(lossbuf)
    if not rank:
     lossval,gradval=(lossbuf/(nloss*world)).tolist()
     m=dict(time=time.strftime('%F %T'),step=step,steps=steps,epoch=round(ep+(k+1)/per,4),loss=round(lossval,7),grad=round(gradval,5),lr=opt.param_groups[0]['lr'],peak_GB=round(torch.cuda.max_memory_allocated()/1e9,2),elapsed=round(time.time()-t0,1))
     umm_swan.train(step, lossval, opt, gradval, reduced=True, epoch=m['epoch'])
     record('train.jsonl',m);savejson(m,M/'latest.json')
     log('step',step,'/',steps,'loss',m['loss'],'lr',round(m['lr'],7),'elapsed',m['elapsed'])
     if step==1 or step%50==0:progress(f"train {step}/{steps} loss={m['loss']} epoch={m['epoch']}")
    lossbuf.zero_();nloss=0
   if k+1==per or step in [50,120]:validate(step,ep+(k+1)/per)
 if not rank:
  progress(f'训练结束，最佳验证 step={beststep}/{steps}。开始独立测试。')
  savejson(dict(steps=step,best_step=beststep,elapsed_s=time.time()-t0),M/'finished.json')
 dist.destroy_process_group()
if __name__=='__main__':fit()
