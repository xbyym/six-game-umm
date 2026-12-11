"""Score the game object controlled by the rule, using the recordings as positive and opposite controls."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from check_bell_guard import classify, layout_scores, reference, video
from simple_event_audit import local_scores, write_movie
from simple_event_data import EXTRA, RAW, Recordings
from train_understanding import jsonout

from runtime_paths import SIMULATOR
sys.path.insert(0,str(SIMULATOR))
import game_world


def read_event_clip(root, split, key):
    """Return the same recorded event window for short clips and opening-frame rollouts."""
    if root.name == 'full-episode-scores':
        movie = video(root.parent/('full-episode-'+split)/(key+'.mp4'))
        assert movie.shape == (48,512,512,3)
        start = int(key.rsplit('-f',1)[1])
        movie = movie[start:start+16]
    else:
        movie = video(root/split/(key+'.mp4'))
    assert movie.shape == (16,512,512,3)
    return movie


def both_objects(gt, targets, frame, centers, box, *, reference_margin=0):
    halfwidth, up, down = box
    checks = [[],[]]
    for x,y in centers:
        for margin in range(reference_margin+1):
            region = np.s_[max(0,y-up-margin):min(256,y+down+margin+1),
                           max(0,x-halfwidth-margin):min(256,x+halfwidth+margin+1)]
            a,b = [m[frame][region].astype(np.float32) for m in gt]
            diff=np.abs(a-b)
            mask=diff.max(-1)>25
            if mask.sum()>=12:
                break
        if mask.sum()<12:
            raise ValueError(('insufficient object contrast',centers,frame,int(mask.sum())))
        scale=diff[mask].mean()
        for j,movie in enumerate(targets):
            pred=movie[frame][region].astype(np.float32)
            own,opposite=(a,b) if j==0 else (b,a)
            err=np.abs(pred-own)[mask].mean()
            alt=np.abs(pred-opposite)[mask].mean()
            checks[j].append(dict(correct=bool(err<.65*scale and alt-err>.15*scale),
                                  relative_error=round(float(err/scale),3),relative_margin=round(float((alt-err)/scale),3)))
            if margin:
                checks[j][-1]['reference_margin_px']=margin
    return [all(x['correct'] for x in rule) for rule in checks],checks


def guard_template(present, absent):
    mask=np.abs(present.astype(np.int16)-absent).max(-1)>25
    assert mask.sum()>=12
    a,b=absent[mask].astype(np.float32),present[mask].astype(np.float32)
    scale=np.abs(b-a).mean()

    def similarity(frame):
        pixels=frame[mask].astype(np.float32)
        return float((np.abs(pixels-a).mean()-np.abs(pixels-b).mean())/scale)

    return similarity


def guard_locations(targets, references):
    """Identify the strongest guard image across both rule destinations and the spawn."""
    templates=[]
    frozen=[]
    for gold,controls in references:
        absent,stationary,_=controls['npc'][-1]
        templates.append(guard_template(gold[-1],absent))
        frozen.append(guard_template(stationary,absent))
    locations=[]
    for j,frame in enumerate(targets):
        sites=[fn(frame) for fn in templates]
        spawn=max(fn(frame) for fn in frozen)
        own=sites[j]
        ok=own>.1 and own-max(sites[1-j],spawn)>.1
        locations.append(dict(sites=sites,spawn=spawn,correct=ok))
    return locations


def object_score(rows,episodes,gt,targets,game):
    first=rows[0]
    t=first['source']['frame']
    if game=='ruins':
        scores=[local_scores(r,m[:8],gt[j][:8],gt[1-j][:8],None) for j,(r,m) in enumerate(zip(rows,targets))]
        assert all(set(s)=={'金门','紫门'} for s in scores)
        return [all(x['ok'] for x in s.values()) for s in scores],scores
    if game=='cloister':
        records=[]
        singles=[]
        references=[]
        for j,r in enumerate(rows):
            gold,controls=reference(r['group'],'full',j,t,16)
            references.append((gold,controls))
            record=classify(targets[j],gold,controls)
            records.append(dict(id=r['id'],generated=record))
            singles.append(all([f['ok'] for f in record[k]['frames'] if lo<=f['frame']<=hi][-1]
                               for k,lo,hi in [('bell',1,8),('npc',9,16)]))
        locations=guard_locations([m[-1] for m in targets],references)
        singles=[passed and loc['correct'] for passed,loc in zip(singles,locations)]
        scores=layout_scores(records)
        scores['layouts'][0]['destinations']=locations
        assert scores['counts']['bell+npc']['eligible']==1
        return singles,scores['layouts']
    if game=='marsh':
        trigger=next(p['frame'] for p in episodes[0]['pulses'] if p['name']=='vortex_entered')
        at=((trigger+3)//4)*4
        assert t<at<=t+8
        centers=[np.rint(np.array(e['observed_xy'][at])*256).astype(int) for e in episodes]
        frame=at-t-1
        box=(11,23,2)
    else:
        if 'archive' in first['source']:
            layout=json.loads((EXTRA/first['source']['archive']).with_name('layout.json').read_text())
        else:
            layout=json.loads((RAW/'groups'/first['group']/'spec.json').read_text())['layout']
        centers=[]
        frame=15
        for j,ep in enumerate(episodes):
            plan=game_world.shot(game,layout['variant'],'v2',spec=layout,commands=layout['commands'],rule_mode=j)
            idx=ep['source_indices'][t+frame+1]
            xy=plan['frames'][idx]['q']
            centers.append((round(256*xy[0]),round(55+146*xy[1])))
        box={'garden':(6,5,5),'freight':(11,19,2),'ferry':(20,21,5)}[game]
    # A partially obscured stream tip in the added layouts can require one more rim of pixels.
    margin = int(game=='garden' and 'archive' in first['source'])
    return both_objects(gt,targets,frame,centers,box,reference_margin=margin)


def score_split(dest,split,read_movie=video,*,episodes=None):
    data=Recordings(None)
    by_id={r['id']:r for r in data.splits[split]}
    if episodes is None:
        episodes={r['id']:r for r in map(json.loads,(RAW/'episodes.jsonl').open()) if r['split']==split}
    selected=json.loads((dest/'selection.json').read_text())[split]
    results={}
    for game,keys in selected.items():
        records=[]
        for key in keys:
            pair=[by_id[key.replace('-r0-',f'-r{j}-')] for j in (0,1)]
            ep=[episodes[r['source']['episode']] for r in pair]
            truth=[]
            for r in pair:
                src=r['source']
                following=by_id[src['episode']+f"-f{src['frame']+8:02d}"]
                truth.append(np.concatenate((data.frames(r)[1:],data.frames(following)[1:])))
            raw=read_movie(dest/split/(key+'.mp4'))
            assert raw.shape==(16,512,512,3)
            clips=[np.split(raw[:,j*256:(j+1)*256],2,axis=2) for j in (0,1)]
            recorded,generated=zip(*clips)
            positive,_=object_score(pair,ep,truth,recorded,game)
            assert all(positive),(key,'recording failed calibration',positive)
            opposite,_=object_score(pair,ep,truth,recorded[::-1],game)
            if any(opposite):raise ValueError((key,'opposite-rule video passed',opposite))
            rules,detail=object_score(pair,ep,truth,generated,game)
            records.append(dict(id=key,rules=rules,both=all(rules),detail=detail))
        results[game]=dict(total=len(records),both=sum(r['both'] for r in records),
                           by_rule=[sum(r['rules'][j] for r in records) for j in (0,1)],records=records)
    jsonout(results,dest/split/'scores.json')
    print(split,{g:v['both'] for g,v in results.items()},flush=True)


def score_persistence(dest, split, read_movie=video, *, episodes=None):
    """Check that both landing/door outcomes also survive at the end of the four-second clip."""
    selected=json.loads((dest/'selection.json').read_text())[split]
    initial=json.loads((dest/split/'scores.json').read_text())
    data=Recordings(None)
    by_id={r['id']:r for r in data.splits[split]}
    if episodes is None:
        episodes={e['id']:e for e in map(json.loads,(RAW/'episodes.jsonl').open()) if e['split']==split}
    output={}
    for game in ('ruins','marsh'):
        cases=[]
        for key,earlier in zip(selected[game],initial[game]['records']):
            assert key==earlier['id']
            rows=[by_id[key.replace('-r0-',f'-r{j}-')] for j in (0,1)]
            raw=read_movie(dest/split/(key+'.mp4'))
            pairs=[np.split(raw[:,j*256:(j+1)*256],2,axis=2) for j in (0,1)]
            rc,pred=zip(*pairs)
            truth=[]
            centers=[]
            for r in rows:
                src=r['source'];next_step=by_id[src['episode']+f"-f{src['frame']+8:02d}"]
                truth.append(np.concatenate((data.frames(r)[1:],data.frames(next_step)[1:])))
                centers.append(np.rint(np.array(episodes[src['episode']]['observed_xy'][src['frame']+16])*256).astype(int))
            def score(images):
                if game=='marsh':return both_objects(truth,images,15,centers,(11,23,2))[0]
                scores=[local_scores(r,m,truth[j],truth[1-j],None) for j,(r,m) in enumerate(zip(rows,images))]
                assert all(set(s)=={'金门','紫门'} for s in scores)
                return [all(x['ok'] for x in s.values()) for s in scores]
            assert all(score(rc)) and not any(score(rc[::-1])),key
            final=score(pred)
            cases.append(dict(id=key,initial=earlier['rules'],last=final,both_times=earlier['both'] and all(final)))
        output[game]=dict(n=len(cases),initial=initial[game]['both'],last=sum(all(r['last']) for r in cases),
                          both_times=sum(r['both_times'] for r in cases),cases=cases)
    jsonout(output,dest/split/'persistence.json')
    return output


def write(path,clips):
    tmp=path.with_suffix('.tmp.mp4')
    write_movie(tmp,clips)
    tmp.replace(path)


def score_long_movies(root, selection, split, rows):
    dest=root/'full-episode-scores'
    (dest/split).mkdir(parents=True,exist_ok=True)
    jsonout(selection,dest/'selection.json')
    def event_window(path):
        full=video(root/('full-episode-'+split)/path.name)
        start=rows[path.stem]['source']['frame']
        assert full.shape==(48,512,512,3)
        return full[start:start+16]
    score_split(dest,split,event_window)
    score_persistence(dest,split,event_window)
