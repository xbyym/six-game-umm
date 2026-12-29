"""Distributed goal-based loop, starting with the saved 200th update. Re-test before any continuation."""
import umm_swan
import os,time,json,gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from online import Online,Bank,evaluate,test_causal
from adaptive import objective,counts
from data import SEED,PARENT
from sparse_readout import SparseReadout
from motion import Motion
from target import METRIC,metric,INTERVAL,THRESHOLD,Sampler,passed,audit,write,plan
from datetime import timedelta

folder=Path('runs/q4-iou60')
def checkpoint(step):return folder/f'step-{step}.pt'
def read(p):return json.loads(p.read_text())
def opt_for(params,lr):
    return torch.optim.AdamW(params,lr=lr,weight_decay=.01,betas=(.9,.95),fused=True)

def sync_grad(params):
    flat=torch.cat([p.grad.flatten()for p in params])
    dist.all_reduce(flat)
    for p,v in zip(params,flat.split([p.numel()for p in params])):
        p.grad.copy_(v.view_as(p))
    del flat
    return nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)

@torch.no_grad()
def causal(net,bank,device):
    diff=test_causal(net,bank,device)
    from adaptive import spatial
    rgb,sel=bank.inputs(np.array([0,1]),device)
    changed=sel.copy();changed[:,2]=(sel[:,2]+1)%6
    all_ids=torch.ones((2,2,7),device=device,dtype=torch.bool)
    def logits(actions):
        return spatial(net(rgb,actions),all_ids)[-1][:,0]
    diff['masks']=(logits(sel)-logits(changed)).abs().max().item()
    assert diff['masks']<.001,diff
    return diff

def run():
    rank=int(os.environ['LOCAL_RANK'])
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device);torch.manual_seed(SEED)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    assert dist.get_world_size()==2
    def log(*a):
        if not rank:print(time.ctime(),*a,flush=True)
    def state(j,phase,**kw):
        if not rank:write(folder/'status.json',dict(step=j,phase=phase,time=time.time(),**kw))
    j=max(int(p.stem.split('-')[-1])for p in folder.glob('step-*.pt'))
    assert j>=200 and j%INTERVAL==0
    if (folder/'success.json').exists():
        assert passed(read(folder/'success.json'))
        dist.destroy_process_group()
        return
    state(j,'加载检查点')
    log('restore',j)
    net=Online(device)
    params={k:p for k,p in net.named_parameters()if p.requires_grad}
    backbone=list(params.values())
    optim=opt_for(backbone,4e-5)
    umm_swan.start('warehouse-until60', dict(architecture='Qwen3.5-4B',batch_global=64))
    net.decoder=SparseReadout().to(device)
    net.decoder_enabled=False
    head=list(net.decoder.parameters())
    auxiliary=opt_for(head,3.5e-4)
    net.motion=Motion().to(device)
    net.motion_enabled=False
    motion=list(net.motion.parameters())
    for p in motion:dist.broadcast(p.data,0)
    temporal=opt_for(motion,.002)
    feed=Bank('train',True);test=Bank('diagnostic')
    dev=Bank('dev')
    assert len(dev.w.uid)==408 and not set(dev.w.layout)&(set(test.w.layout)|set(feed.w.layout))
    (folder/'dev').mkdir(exist_ok=True)
    initial=read(Path('runs/q4-local-after100/config.json'))
    assert initial['batch']==64 and initial['micro']==32 and initial['seed']==SEED
    assert initial['extra_ids']==feed.w.extra_ids and initial['train']==len(feed.w.uid)
    assert not set(feed.w.layout)&set(test.w.layout)
    sampler=Sampler(feed.w)
    def decoder():return 'motion' if net.motion_enabled else ('sparse' if net.decoder_enabled else 'direct')
    def restore(step):
        saved=torch.load(checkpoint(step),map_location='cpu',weights_only=True)
        assert step==saved['step'] and list(params)==list(saved['model'])
        with torch.no_grad():
            for name,p in params.items():p.copy_(saved['model'][name])
        optim.load_state_dict(saved['optimizer'])
        assert len(optim.state)==len(params)
        if step==200:assert all(int(s['step'])==step for s in optim.state.values())
        net.motion_enabled=saved.get('decoder')=='motion'
        net.decoder_enabled=net.motion_enabled or saved.get('decoder')=='sparse'
        if net.motion_enabled:
            net.motion.load_state_dict(saved['motion'])
            temporal.load_state_dict(saved['temporal'])
        if net.decoder_enabled:
            net.decoder.load_state_dict(saved['head'])
            auxiliary.load_state_dict(saved['auxiliary'])
        log('restored',step,decoder(),len(optim.state),'optimizer tensors')
    restore(j)
    proof=causal(net,feed,device)
    if not rank:
        write(folder/'config.json',dict(parent=str(PARENT),seed=SEED,steps=None,world=2,micro=32,batch=64,
               train=len(feed.w.uid),double=int(feed.w.double.sum()),params=sum(p.numel()for p in backbone),
               optional_sparse_params=sum(p.numel()for p in head),motion_params=sum(p.numel()for p in motion),causal=proof,extra_ids=feed.w.extra_ids,
               resume=str(checkpoint(j)),start=j,accumulation=1,batch_vision=True,prefetch=True,
               eval_every=INTERVAL,threshold=THRESHOLD,metric=METRIC,comparison='>',n_double=52))
    log('causal',proof)
    def save(j,policy):
        if not rank:
            d=dict(step=j,model={k:v.detach().cpu()for k,v in params.items()},optimizer=optim.state_dict(),
                   decoder=decoder(),policy=policy)
            if net.decoder_enabled:d.update(head=net.decoder.state_dict(),auxiliary=auxiliary.state_dict())
            if net.motion_enabled:d.update(motion=net.motion.state_dict(),temporal=temporal.state_dict())
            tmp=folder/'checkpoint.tmp'
            torch.save(d,tmp)
            tmp.replace(checkpoint(j))
        dist.barrier()

    def share(value):
        data=[value if not rank else None]
        dist.broadcast_object_list(data,src=0,device=device)
        return data[0]
    def assess(j):
        policy=None
        result=None
        state(j,'全量评测',decoder=decoder())
        optim.zero_grad(set_to_none=True);auxiliary.zero_grad(set_to_none=True);temporal.zero_grad(set_to_none=True)
        gc.collect();torch.cuda.empty_cache()
        if share(not (folder/f'diagnostic-{j}.json').exists()):
            log('evaluation start',j,decoder())
            evaluate(net,test,device,folder,j,16)
        dist.barrier()
        if not rank:
            result=audit(folder,j,test.w,test.labels)
            result['decoder']=decoder()
        result=share(result)
        if not passed(result):
            dev_file=folder/'dev'/f'diagnostic-{j}.json'
            if share(not dev_file.exists()):
                log('W/L/M dev set',j)
                evaluate(net,dev,device,folder/'dev',j,16)
            if not rank:
                other=read(dev_file)
                assert other['windows']==408
                result['dev']=[other['free'][k]for k in ('first_iou','second_iou')]
        if not rank:
            write(folder/f'audit-{j}.json',result)
            umm_swan.log(j, dict(double_push_IoU=metric(result),result=result), 'Diagnostic')
            history=[read(folder/f'audit-{i}.json')for i in range(100,j+1,100)]
            policy=plan(history)
            best=max(history,key=metric)
            write(folder/'best.json',dict(**best,checkpoint=str(checkpoint(best['step']))))
            write(folder/f'plan-{j}.json',policy)
            log('result',j,'double push IoU',result['double'],'second push pass',policy['done'],'policy',policy)
            if policy['done']:
                assert passed(result)
                write(folder/'success.json',dict(**result,checkpoint=str(checkpoint(j))))
                state(j,'同箱第二推达标',decoder=decoder())
        dist.barrier()
        torch.cuda.empty_cache()
        return share(policy)

    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            policy=assess(j)
            if policy['done']:break
            if policy['restore'] is not None:restore(policy['restore'])
            if policy['decoder']!=decoder():
                assert not net.motion_enabled and policy['decoder']=='motion'
                net.decoder_enabled=True
                net.motion_enabled=True
                proof=causal(net,feed,device)
                if not rank:write(folder/f'causal-motion-{j}.json',proof)
                log('enable learned second-step motion',proof)
            assert policy['decoder']==decoder()
            net.train()
            def sample(step):
                return sampler.batch(step,policy).reshape(2,32)[rank]
            pending=pool.submit(feed.warm,sample(j+1))
            end=j+INTERVAL
            state(j,'训练中',decoder=decoder(),next_eval=end)
            torch.cuda.reset_peak_memory_stats()
            begin=prev=j
            tic=time.monotonic()
            while j<end:
                j+=1
                pending.result()
                ix=sample(j)
                if j<end:pending=pool.submit(feed.warm,sample(j+1))
                optim.zero_grad(set_to_none=True);auxiliary.zero_grad(set_to_none=True);temporal.zero_grad(set_to_none=True)
                b=feed.targets(ix,device)
                den=counts(b,net.motion_enabled);dist.all_reduce(den)
                b['gt']=torch.as_tensor(feed.labels[ix],device=device)
                rgb,sel=feed.inputs(ix,device)
                if policy['photometric']:
                    # Mild global contrast and brightness on half of training images. No geometric change.
                    rng=np.random.default_rng(SEED+1000003*j+rank)
                    a=rng.uniform(-1,1,(len(ix),2))*rng.integers(0,2,(len(ix),1))
                    delta=torch.as_tensor(a,dtype=torch.float32,device=device)
                    rgb=((rgb.float()-128)*(1+.10*delta[:,0,None,None,None])+128+10*delta[:,1,None,None,None]).clamp_(0,255)
                parts=objective(net(rgb,sel),b,den,policy)
                del rgb
                parts.sum().backward()
                total=parts.detach()
                del parts,b
                norm=sync_grad(backbone)
                if net.decoder_enabled:hnorm=sync_grad(head)
                if net.motion_enabled:mnorm=sync_grad(motion)
                optim.param_groups[0]['lr']=policy['lr']
                optim.step()
                if net.decoder_enabled:
                    auxiliary.param_groups[0]['lr']=policy['head_lr']
                    auxiliary.step()
                if net.motion_enabled:
                    temporal.param_groups[0]['lr']=policy['motion_lr']
                    temporal.step()
                if j<=begin+3 or j%5==0:
                    dist.all_reduce(total)
                    peaks=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device)
                    dist.all_reduce(peaks,op=dist.ReduceOp.MAX)
                    peak,reserved=[round(x/2**20,1)for x in peaks.tolist()]
                    elapsed=time.monotonic()-tic
                    hz=64*(j-prev)/elapsed
                    if not rank:
                        stats=dict(step=j,seconds=elapsed,updates=j-prev,samples_per_second=hz,
                                   losses=total.tolist(),grad=norm.item(),head_grad=hnorm.item()if net.decoder_enabled else None,
                                   motion_grad=mnorm.item()if net.motion_enabled else None,peak_alloc_MiB=peak,peak_reserved_MiB=reserved,decoder=decoder())
                        umm_swan.train(j, sum(stats['losses']), optim, norm, reduced=True, terms=stats['losses'], samples_per_second=hz)
                        with (folder/'speed.jsonl').open('a')as f:f.write(json.dumps(stats,allow_nan=False)+'\n')
                        state(j,'训练中',decoder=decoder(),next_eval=end,speed=hz,losses=stats['losses'])
                        log(j,decoder(),stats['losses'],stats['grad'],'peak MiB',peak,'samples/s',round(hz,2))
                    prev=j;tic=time.monotonic()
            state(j,'保存检查点',decoder=decoder())
            save(j,policy)
    dist.destroy_process_group()

if __name__=='__main__':run()
