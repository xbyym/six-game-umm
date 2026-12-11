"""Evaluate generated training clips first, with an explicit static-video comparator."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from train_understanding import jsonout
from simple_event_data import EXTRA, RAW, RUN

from runtime_paths import SIMULATOR as SOURCE
sys.path.insert(0,str(SOURCE))
import game_world
from runtime_paths import FFMPEG


def mean_error(x,y,mask):
    return float(np.abs(x.astype('float32')-y.astype('float32'))[mask].mean())


def moving_object(row,field):
    src=row['source']
    if 'archive' in src:
        layout=json.loads((EXTRA/row['group']/'layout.json').read_text())
        case='full'
        mode=int(src['episode'][-1])
    else:
        folder=RAW/'groups'/row['group']
        layout=json.loads((folder/'spec.json').read_text())['layout']
        case=src['episode'].rsplit('-',2)[-2]
        mode=int(src['episode'][-1])
    cmds=layout['commands'].copy()
    if case=='omit':cmds[layout['primary']]='wait'
    if case=='short':cmds[layout['secondary']]='wait'
    plan=game_world.shot('cloister',layout['variant'],'v2',spec=layout,commands=cmds,rule_mode=mode)
    indices=[0]
    for step in plan['steps']:
        begin,end=step['frames']
        indices.extend(begin+((end-begin+1)*j+3)//4-1 for j in range(1,5))
    start=src['frame']
    masks=np.zeros((8,256,256),bool)
    for j,f in enumerate(indices[start+1:start+9]):
        q=plan['frames'][f][field]
        x,y=round(256*q[0]),round(55+146*q[1])
        w,h=(12,30) if field=='npc' else (5,10)
        masks[j,max(0,y-h):min(256,y+3),max(0,x-w):min(256,x+w+1)]=True
    return masks


def local_scores(row,pred,gt,other,static):
    result={}
    if row['game']=='ruins':
        for p in row['target']['points']:
            if p['name'] not in ('金门','紫门'):continue
            x,y=p['xy']; region=np.s_[-1,y-12:y+13,x-12:x+13]
            a,b,v=[z[region] for z in (gt,other,pred)]
            mask=np.abs(a.astype(float)-b).max(-1)>35
            if mask.sum()>15:
                own=mean_error(v,a,mask);alt=mean_error(v,b,mask)
                result[p['name']]=dict(own=own,alternative=alt,ok=own<26 and own+2<alt)
    if row['game']=='cloister':
        for name,field in [('守卫','npc'),('铃铛','q')]:
            region=moving_object(row,field)
            mask=region & (np.abs(gt.astype(float)-static).max(-1)>30)
            if mask.sum()<18:continue
            own=mean_error(pred,gt,mask); still=mean_error(static,gt,mask)
            ok=own<still
            if field=='npc':
                diff=region & (np.abs(gt.astype(float)-other).max(-1)>25)
                if diff.sum()>=18:
                    ok=ok and mean_error(pred,gt,diff)<mean_error(pred,other,diff)
            result[name]=dict(own=own,static=still,ok=ok)
    return result


def write_movie(path,clips):
    canvas=np.concatenate([np.concatenate((gt,pred),axis=2) for gt,pred in clips],axis=1)
    subprocess.run([FFMPEG,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','512x512','-r','4','-i','-','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)],input=canvas.tobytes(),check=True)


def guard_continuations(data,fit_pairs):
    """The second recorded block contains the guard response to the throw in the first."""
    by_id={r['id']:r for r in data.splits['train']}
    pairs=[]
    for pair in fit_pairs:
        if pair[0]['game']!='cloister':
            continue
        following=[]
        for row in pair:
            source=row['source']
            key=source['episode']+f"-f{source['frame']+8:02d}"
            next_row=by_id[key]
            assert next_row['group']==row['group'] and next_row['input']['rule']==row['input']['rule']
            assert np.array_equal(data.frames(row)[-1],data.frames(next_row)[0])
            following.append(next_row)
        assert following[0]['input']['actions']==following[1]['input']['actions']
        pairs.append(tuple(following))
    return pairs


@torch.inference_mode()
def measure(model,data,pairs,output,continuation=False):
    import joint
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    for pair in pairs:
        items=[data.item(r) for r in pair]
        raw=[data.frames(r) for r in pair]
        if not continuation:
            assert np.array_equal(raw[0][0],raw[1][0]),[r['id'] for r in pair]
        h=items[0][1]
        noise=.3*torch.randn(h[1:].shape,generator=torch.Generator(device=h.device).manual_seed(5120 if continuation else 5119),device=h.device)
        xs=[item[1][1:].float()+noise for item in items]
        for t in (1.,.75,.5,.25):
            with torch.autocast('cuda',torch.bfloat16):
                preds=model(pair,items,xs,[h.new_tensor(t)]*2)
            xs=[x-.25*v for x,(v,e) in zip(xs,preds)]
        clips=[];checks=[]
        for i,(r,x,(_,ev)) in enumerate(zip(pair,xs,preds)):
            movie=data.codec.decode(torch.cat((items[i][1][:1],x)))[1:]
            pred=np.stack([cv2.resize(v,(256,256),interpolation=cv2.INTER_AREA) for v in movie])
            gt=raw[i][1:];other=raw[1-i][1:];static=np.broadcast_to(raw[i][0],gt.shape)
            mask=np.abs(gt.astype(float)-other).max(-1)>25
            if mask.sum()<24:
                raise ValueError(('too few distinguishing pixels',r['id']))
            own=mean_error(pred,gt,mask);alt=mean_error(pred,other,mask)
            local=local_scores(r,pred,gt,other,static)
            checks.append(dict(id=r['id'],own=own,other=alt,rule_ok=own<alt,objects=local,
                 events_ok=bool(torch.equal(ev[0].sigmoid()>=.45,joint.truth(r,model.labels)[2].bool()))))
            clips.append((gt,pred))
        write_movie(output/(pair[0]['id']+'.mp4'),clips)
        records.append(dict(game=pair[0]['game'],both=all(c['rule_ok'] for c in checks),rules=checks))
    jsonout(records,output/'scores.json')
    return [sum(x['both'] for x in records),len(records)]


def audit(model,data,fit,step):
    previous=model.training
    try:
        model.eval()
        root=RUN/f'audit-{step:06d}'
        train=measure(model,data,fit,root/'train-fit')
        print('train fit',step,train,flush=True)
        response=measure(model,data,guard_continuations(data,fit),root/'train-response',continuation=True)
        from check_bell_guard import assess
        assess(root/'train-response')
        replay_groups={r['group'] for pair in fit for r in pair}
        conventional=measure(model,data,data.audit_pairs('train',2,replay_groups),root/'train-usual')
        val=measure(model,data,data.audit_pairs('val',2),root/'val')
        print('validation',step,val,flush=True)
        jsonout(dict(step=step,train_fit=train,train_response=response,train_usual=conventional,val=val),root/'summary.json')
    finally:
        model.train(previous)
