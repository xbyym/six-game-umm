"""Check the event in each exact clip replayed during training, before scoring generalization."""
import argparse
import json

import numpy as np

from check_bell_guard import classify, reference, video
from simple_event_audit import local_scores
from simple_event_data import RAW, RUN, Recordings
from six_game_event_scores import both_objects, game_world, guard_locations
from train_understanding import jsonout


def recorded_commands(ep, layout):
    moves=[]
    for action in ep['actions']:
        if action['button']!='none':
            moves.append(action['button'])
        else:
            move=action['move']
            if layout['mirror']:move={'left':'right','right':'left'}.get(move,move)
            moves.append('wait' if move in ('wait','stay') else move)
    return moves


def score_object(pair, truths, images, episodes):
    r=pair[0];src=r['source'];t=src['frame'];game=r['game']
    if game=='ruins':
        objects=[local_scores(row,movie,truths[j],truths[1-j],None)
                 for j,(row,movie) in enumerate(zip(pair,images))]
        assert all(set(o)=={'金门','紫门'} for o in objects)
        return [all(x['ok'] for x in o.values()) for o in objects]
    time=7
    if game=='marsh':
        trigger=next(p['frame'] for p in episodes[0]['pulses'] if p['name']=='vortex_entered')
        at=((trigger+3)//4)*4
        assert t<at<=t+8
        time=at-t-1
        centers=[np.rint(np.array(e['observed_xy'][at])*256).astype(int) for e in episodes];box=(11,23,2)
    elif game=='garden' and any(e['name']=='幼苗开花' for row in pair for a in row['target']['actions'] for e in a['events']):
        centers=[next(o['xy'] for o in r['target']['points'] if o['name']=='有幼苗的花畦')];box=(8,12,2)
    else:
        layout=json.loads((RAW/'groups'/r['group']/'spec.json').read_text())['layout']
        centers=[]
        for mode,ep in enumerate(episodes):
            plan=game_world.shot(game,layout['variant'],'v2',spec=layout,commands=recorded_commands(ep,layout),rule_mode=mode)
            assert [s['action'] for s in plan['steps']]==ep['actions']
            x,y=plan['frames'][ep['source_indices'][t+time+1]]['q']
            centers.append((round(256*x),round(55+146*y)))
        box={'ferry':(20,21,5),'garden':(6,5,5),'freight':(11,19,2)}[game]
    return both_objects(truths,images,time,centers,box)[0]


def score(step):
    root=RUN/f'audit-{step:06d}'
    data=Recordings(None)
    rows={r['id']:r for r in data.splits['train']}
    eps={ep['id']:ep for ep in map(json.loads,(RAW/'episodes.jsonl').open()) if ep['split']=='train'}
    keys=[s for s in json.loads((RUN/'config.json').read_text())['fit_ids'] if '-r0-' in s]
    assert len(keys)==18
    records={}
    for key in keys:
        pair=[rows[key.replace('-r0-',f'-r{m}-')] for m in (0,1)]
        r=pair[0];game=r['game']
        clip=video(root/'train-fit'/(key+'.mp4'))
        imgs=[np.split(clip[:,m*256:(m+1)*256],2,axis=2) for m in (0,1)]
        rec,pred=zip(*imgs)
        if game=='cloister':
            t=r['source']['frame']
            next_key=r['source']['episode']+f'-f{t+8:02d}'
            response=video(root/'train-response'/(next_key+'.mp4'))
            checks=[]
            refs=[];recorded_ends=[];generated_ends=[]
            for mode in (0,1):
                first,cs=reference(r['group'],'full',mode,t,8)
                next_gold,ns=reference(r['group'],'full',mode,t+8,8)
                rs,rp=np.split(response[:,mode*256:(mode+1)*256],2,axis=2)
                refs.append((next_gold,ns))
                recorded_ends.append(rs[-1]);generated_ends.append(rp[-1])
                def last(movie,gold,controls,obj):
                    return classify(movie,gold,controls)[obj]['frames'][-1]['ok']
                assert last(rec[mode],first,cs,'bell') and last(rs,next_gold,ns,'npc')
                checks.append(last(pred[mode],first,cs,'bell') and last(rp,next_gold,ns,'npc'))
            assert all(x['correct'] for x in guard_locations(recorded_ends,refs)),key
            assert not any(x['correct'] for x in guard_locations(recorded_ends[::-1],refs)),key
            locations=guard_locations(generated_ends,refs)
            checks=[ok and point['correct'] for ok,point in zip(checks,locations)]
        else:
            truths=[data.frames(row)[1:] for row in pair]
            episodes=[eps.get(row['source']['episode']) for row in pair]
            check=lambda samples:score_object(pair,truths,samples,episodes)
            assert all(check(rec)) and not any(check(rec[::-1])),key
            checks=check(pred)
        records.setdefault(game,[]).append(dict(id=key,rules=checks,both=all(checks)))
    result={k:dict(both=sum(r['both'] for r in v),total=len(v),records=v) for k,v in records.items()}
    jsonout(result,root/'replayed-training-events.json')
    print(step,{k:v['both'] for k,v in result.items()},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int);score(ap.parse_args().step)
