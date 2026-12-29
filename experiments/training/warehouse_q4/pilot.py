import umm_swan
import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
"""Small CPU experiment. The diagnostic set is evaluated only at the fixed endpoints."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from data import Windows,SEED,PARENT
from adaptive import CachedLastLayer, objective
from score import predict,score

def load(w,limit):
    ids=w.pilot()[:limit]
    values=[]
    for i in ids:
        with np.load(f'pilot/features/{w.split}-{i}.npz') as z:
            values.append({k:torch.from_numpy(z[k])for k in ('raw','down','ev')})
    arrays={k:torch.stack([d[k] for d in values])for k in values[0]}
    arrays.update({k:torch.from_numpy(getattr(w,k)[ids])for k in ('flags','event','state','valid')})
    arrays['gt']=torch.from_numpy(w.labels()[ids])
    return ids,arrays

@torch.no_grad()
def evaluate(net,w,ids,data,folder,step):
    pieces=[]
    for i in range(0,len(ids),4):
        out=net(data['raw'][i:i+4],data['down'][i:i+4])
        if step==0:assert torch.equal(out['ev'].argmax(-1),data['ev'][i:i+4].argmax(-1))
        pieces.append(predict(out))
    p={k:np.concatenate([z[k] for z in pieces])for k in pieces[0]}
    metrics=score(w,ids,p,data['gt'].numpy())
    print('diagnostic',step,metrics,flush=True)
    umm_swan.log(step, metrics, 'Diagnostic')
    np.savez_compressed(folder/f'pred-{step}.npz',ids=ids,**p)
    (folder/f'scores-{step}.json').write_text(json.dumps(metrics,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--test',type=int,default=64)
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--out',default='pilot/result')
    a=p.parse_args()
    torch.manual_seed(SEED)
    folder=Path(a.out);folder.mkdir(exist_ok=True,parents=True)
    net=CachedLastLayer()
    print('LoRA params',sum(x.numel() for x in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,betas=(.9,.95))
    umm_swan.start('warehouse-pilot', dict(steps=a.steps))
    ids,train=load(Windows('train'),a.n)
    (folder/'config.json').write_text(json.dumps(dict(**vars(a),seed=SEED,train_ids=ids.tolist(),parent=str(PARENT)),indent=2))
    for j in range(1,a.steps+1):
        ii=torch.randint(len(ids),(a.batch,))
        b={k:v[ii]for k,v in train.items()}
        z=net(b['raw'],b['down'])
        loss=objective(z,b)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.param_groups[0]['lr']=.001*min(1,j/15)*(.15+.85*(1+np.cos(np.pi*j/a.steps))/2)
        opt.step()
        if j<=3 or j%10==0:umm_swan.train(j, loss.sum(), opt, gn)
        if j<=3 or j%20==0:print(time.ctime(),j,loss.detach().numpy(),gn.item(),flush=True)
    torch.save(dict(A=net.A.detach(),B=net.B.detach(),step=j),folder/'adapter.pt')
    w=Windows('diagnostic')
    test_ids,test=load(w,a.test)
    evaluate(CachedLastLayer(),w,test_ids,test,folder,0)
    evaluate(net,w,test_ids,test,folder,a.steps)
if __name__=='__main__':main()
