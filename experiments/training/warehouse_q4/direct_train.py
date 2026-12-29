import umm_swan
"""Continue from step 200 with the same training batches; never instantiate extra parameters."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,math
import torch
import numpy as np
from torch import nn
import torch.distributed as dist
from online import Bank
from adaptive import objective,counts
from target import write,passed,metric,METRIC
from data import SEED
D=Path('runs/q4-uniform-direct')
OLD=Path('runs/q4-iou60')
def read(p):return json.loads(p.read_text())

def uniform_batch(n,step):
    return np.random.default_rng(SEED+step).integers(0,n,64)

def base_lr(step):
    # Keep the original global schedule. After step 500 keep its final rate.
    return 8e-5*min(1,step/30)*(.15+.85*(1+math.cos(math.pi*min(step,500)/500))/2)

def train(net,pars,weights,check,test,assess,device,rank,share,log,folder=D,joint=False,feedback=False,handoff=False):
    D=folder
    start=200
    if feedback:from mask_feedback import teacher_mask
    parent=OLD
    mode='mask_feedback' if feedback else 'joint_queries' if joint else 'direct_only'
    params=list(pars.values())
    opt=torch.optim.AdamW(params,lr=4e-5,weight_decay=.01,betas=(.9,.95),fused=True)
    umm_swan.start('warehouse-direct_train-'+mode, dict(architecture='Qwen3.5-4B',batch_global=64,mode=mode))
    feed=Bank('train',True)
    assert not set(feed.w.layout)&set(test.w.layout)
    assert feed.w.extra_ids==read(OLD/'config.json')['extra_ids']
    dev=Bank('dev')
    assert not set(feed.w.layout)&set(dev.w.layout)
    assert not set(test.w.layout)&set(dev.w.layout)
    if not rank:(D/'dev').mkdir(exist_ok=True)
    dist.barrier()
    j=share(max([start]+[int(p.stem.split('-')[-1]) for p in D.glob('step-*.pt')]))
    def restore(step):
        path=(parent if step==start else D)/f'step-{step}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['step']==step and 'head'not in ck and 'motion' not in ck
        if step>start:assert ck['uniform'] and ck['joint_queries']==joint and ck['feedback']==feedback
        weights(ck)
        opt.load_state_dict(ck['optimizer'])
        assert len(opt.state)==len(params)
        assert all(int(s['step'])==step for s in opt.state.values())
        log('restored clean checkpoint',path)
    restore(j)
    proof=check()
    log('visibility check',mode,proof)
    def status(phase,**kw):
        if not rank:write(D/'status.json',dict(step=j,phase=phase,utc=time.time(),**kw))
    if not rank:
        write(D/'config.json',dict(resume=str(parent/f'step-{start}.pt'),start=start,micro=32,world=2,batch=64,
           seed=SEED,train=len(feed.w.uid),decoder='direct',trainable=sum(p.numel()for p in params),
           added=0,uniform=True,sampling='uniform, 64 draws with replacement',loss='original shared objective',dev=len(dev.w.uid),parameter_names=list(pars),joint_queries=joint,feedback=feedback,visibility=proof,criterion=METRIC,threshold=.60,interval=100))
    history=[]
    for step in range(300,j+1,100):
        if step<j:assert (D/f'diagnostic-{step}.json').exists()
        history.append(assess(D,step,mode))
    with ThreadPoolExecutor(max_workers=1) as pool:
        while not history or not passed(history[-1]):
            if handoff and j>=400:
                if not rank:
                    write(D/'handoff.json',dict(next='mask_feedback',step=j,iou=metric(history[-1])))
                    status('handoff',next='mask_feedback')
                return
            end=j+100
            p=dict(sampling='uniform',loss='original shared objective',lr_start=base_lr(j+1),lr_end=base_lr(end))
            log('UNIFORM',mode,j+1,end,p)
            ids=np.stack([uniform_batch(len(feed.w.uid),t) for t in range(j+1,end+1)])
            if feedback and end<=400:
                assert np.array_equal(ids,np.load(Path('runs/q4-uniform-joint')/f'indices-{end}.npy'))
            if not rank:
                np.save(D/f'indices-{end}.npy',ids)
                write(D/f'plan-{j}.json',p)
            block=ids.reshape(100,2,32)[:,rank]
            net.train()
            pending=pool.submit(feed.warm,block[0])
            status('training',next_eval=end)
            tic=time.monotonic();prev=j
            for ix,rows in enumerate(block):
                j+=1
                pending.result()
                if ix<99:pending=pool.submit(feed.warm,block[ix+1])
                opt.zero_grad(set_to_none=True)
                b=feed.targets(rows,device)
                den=counts(b);dist.all_reduce(den)
                b['gt']=torch.as_tensor(feed.labels[rows],device=device)
                inputs=feed.inputs(rows,device)
                out=net(*inputs,first_mask=teacher_mask(b)) if feedback else net(*inputs)
                del inputs
                terms=objective(out,b,den)
                assert terms.shape==(4,)
                terms.sum().backward()
                total=terms.detach()
                del terms,out,b
                grad=torch.cat([v.grad.flatten()for v in params])
                dist.all_reduce(grad)
                for v,g in zip(params,grad.split([v.numel()for v in params])):
                    v.grad.copy_(g.view_as(v))
                del grad,g
                norm=nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                opt.param_groups[0]['lr']=base_lr(j)
                opt.step()
                if ix<2 or j%5==0:
                    dist.all_reduce(total)
                    loss=total.tolist();hz=64*(j-prev)/(time.monotonic()-tic)
                    umm_swan.train(j, sum(loss), opt, norm, reduced=True, terms=loss, samples_per_second=hz)
                    status('training',next_eval=end,loss=loss,samples_per_second=hz)
                    log(j,mode,loss,'grad',float(norm),'samples/s',round(hz,3))
                    prev=j;tic=time.monotonic()
            assert j==end
            opt.zero_grad(set_to_none=True)
            if not rank:
                assert list(pars)==[k for k,v in net.named_parameters()if v.requires_grad]
                tmp=D/'saving.tmp'
                torch.save(dict(step=j,model={k:v.detach().cpu()for k,v in pars.items()},optimizer=opt.state_dict(),
                                policy=p,decoder='direct',added=0,uniform=True,joint_queries=joint,feedback=feedback),tmp)
                tmp.replace(D/f'step-{j}.pt')
            dist.barrier()
            status('evaluating')
            result=assess(D,j,mode)
            history.append(result)
            umm_swan.log(j, dict(double_push_IoU=metric(result),result=result), 'Diagnostic')
            from online import evaluate
            evaluate(net,dev,device,D/'dev',j,16)
            torch.cuda.empty_cache()
            if not rank:
                best=max(history,key=metric)
                write(D/'best.json',best)
        if not rank:
            write(D/'success.json',history[-1])
            status('passed',iou=metric(history[-1]))
