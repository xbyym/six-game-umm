"""Cross the visible arrow/rune with both rules on the same map, actions, noise and model."""
import argparse
import json
import sys

import cv2
import numpy as np
import torch

import joint
from simple_event_audit import local_scores, write_movie
from simple_event_data import RAW, RUN, Recordings
from six_game_event_scores import both_objects
from test_video_review import ReviewModel, render_block
from train_understanding import jsonout

from runtime_paths import SIMULATOR
sys.path.insert(0,str(SIMULATOR))
import navigation


def contrast(pair, gold, predictions, mask):
    a,b=pair
    difference=(gold[a]-gold[b])[mask]
    scale=np.sum(difference*difference)
    assert scale>0
    return round(float(np.sum((predictions[a]-predictions[b])[mask]*difference)/scale),4)


def score_layout(net, codec, pair, data, folder):
    row=pair[0];game=row['game'];start=row['source']['frame']
    layout=json.loads((RAW/'groups'/row['group']/'spec.json').read_text())['layout']
    station=np.array(navigation.center(navigation.transform(layout['station'],layout['orientation'])))
    gold={};pred={};starts={};score={};centers={}
    for flipped in (0,1):
        variant=dict(layout,color=layout['color']^flipped)
        clips=[]
        for mode,r in enumerate(pair):
            frames,ep=navigation.episode(game,variant,'route1',mode)
            assert ep['actions'][start//4:start//4+2]==r['input']['actions']
            assert ep['rule']==r['input']['rule']
            movie=np.stack([np.asarray(f) for f in frames[start:start+9]])
            first=movie[0];starts[flipped,mode]=first
            if flipped==0:
                original=data.frames(r)
                assert np.mean(np.abs(movie.astype(np.float32)-original))<6,(r['id'],'simulator vs recording')
            anchor=cv2.resize(first,(320,320),interpolation=cv2.INTER_CUBIC)
            rendered=render_block(net,codec,r,first,anchor,5119)
            generated=np.stack([cv2.resize(f,(256,256),interpolation=cv2.INTER_AREA) for f in rendered])
            clips.append((movie[1:],generated))
            if game=='marsh':
                pulse=next(e['frame'] for e in ep['pulses'] if e['name']=='vortex_entered')
                at=((pulse+3)//4)*4
                assert start<at<=start+8
            else:
                at=start+8
            centers[flipped,mode]=np.rint(np.array(ep['observed_xy'][at])*256).astype(int)
            gold[flipped,mode]=movie[at-start].astype(np.float32)
            pred[flipped,mode]=generated[at-start-1].astype(np.float32)
        path=folder/(row['id']+f'-cue{flipped}.mp4')
        partial=path.with_suffix('.tmp.mp4');write_movie(partial,clips);partial.replace(path)
        truth=[c[0] for c in clips]
        def classify(targets):
            if game=='marsh':
                return both_objects(truth,targets,at-start-1,[centers[flipped,m] for m in (0,1)],(11,23,2))[0]
            scores=[local_scores(r,m,truth[j],truth[1-j],None) for j,(r,m) in enumerate(zip(pair,targets))]
            assert all(set(s)=={'金门','紫门'} for s in scores)
            return [all(v['ok'] for v in s.values()) for s in scores]
        assert all(classify(truth)) and not any(classify(truth[::-1]))
        score[flipped]=classify([c[1] for c in clips])
    for cue in (0,1):
        assert np.array_equal(starts[cue,0],starts[cue,1])
    changed=np.any(starts[0,0]!=starts[1,0],axis=-1)
    y,x=np.where(changed)
    assert len(x)>0 and abs(x-station[0]).max()<=12 and abs(y-station[1]).max()<=12
    # At the event destinations the joint flip should exactly cancel in the simulator.
    mask=np.abs(gold[0,0]-gold[0,1]).max(-1)>30
    sx,sy=station
    mask[sy-13:sy+14,sx-13:sx+14]=False
    assert mask.sum()>=20
    for m in (0,1):
        assert np.array_equal(gold[0,m][mask],gold[1,1-m][mask])
    rule=[contrast(((cue,0),(cue,1)),gold,pred,mask) for cue in (0,1)]
    cue=[contrast(((0,m),(1,m)),gold,pred,mask) for m in (0,1)]
    return dict(id=row['id'],start=start,at=at,changed_input_pixels=int(changed.sum()),
                matched=score[0],flipped=score[1],rule_contrast=rule,cue_contrast=cue)


@torch.inference_mode()
def run(step):
    root=RUN/f'audit-{step:06d}'
    sample=json.loads((RUN/'audit-011500/six-game-validation/selection.json').read_text())
    dest=root/'navigation-cue-by-rule';dest.mkdir(exist_ok=True)
    joint.cuda=lambda _:torch.device('cuda:0')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    for i,gb in enumerate((3.4,3.7)):
        torch.cuda.set_per_process_memory_fraction(gb*2**30/torch.cuda.get_device_properties(i).total_memory,i)
    data=Recordings(None)
    net=ReviewModel(RUN/'checkpoints'/f'step-{step:06d}',data.labels)
    codec=joint.Codec(torch.device('cuda:1'));codec.vae.model.requires_grad_(False).eval()
    result={}
    for split in ('train','val'):
        rows={r['id']:r for r in data.splits[split]}
        folder=dest/split;folder.mkdir(exist_ok=True)
        result[split]={}
        for game in ('marsh','ruins'):
            records=[]
            for key in sample[split][game]:
                receipt=folder/(key+'.json')
                if not receipt.is_file():
                    pair=[rows[key.replace('-r0-',f'-r{m}-')] for m in (0,1)]
                    jsonout(score_layout(net,codec,pair,data,folder),receipt)
                records.append(json.loads(receipt.read_text()))
            summary={k:sum(all(r[k]) for r in records) for k in ('matched','flipped')}
            summary.update(both=sum(all(r['matched']+r['flipped']) for r in records), total=len(records))
            for k in ('rule_contrast','cue_contrast'):
                summary[k]=round(float(np.median([v for r in records for v in r[k]])),3)
            result[split][game]=summary
            print(split,game,summary,flush=True)
        jsonout(result,dest/'summary.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    run(parser.parse_args().step)
