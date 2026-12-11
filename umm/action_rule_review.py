"""Cross an actual trigger versus one wait action with both rules, in all six games."""
import argparse
import json

import cv2
import numpy as np
import torch

from check_bell_guard import video
from expand_event_layouts import games, ground
from simple_event_audit import write_movie
from simple_event_data import EXTRA, RAW, RUN, Recordings
from train_understanding import jsonout


def source_layout(game, split, index):
    if split=='val':
        group=f'{game}-val-{index:03d}'
        return group,json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
    old=game in ('ruins','cloister')
    group=f"{game}-{'extra' if old else 'extra2'}-{index:03d}"
    folder=EXTRA if old else EXTRA/'remaining-four'
    return group,json.loads((folder/group/'layout.json').read_text())


def intervention(game, layout):
    nav=game in ('ruins','marsh')
    arms={};centers={}
    for arm in ('trigger','wait'):
        for mode in (0,1):
            if nav:
                variant=layout
                if arm=='wait':
                    choices=[list(route) for route in layout['choices']]
                    choices[0][action_index]='wait'
                    variant=dict(layout,choices=choices)
                frames,ep=games.navigation.episode(game,variant,'route1',mode)
            else:
                case='full' if arm=='trigger' else 'omit'
                frames,ep=games.classic.episode(game,layout,case,mode)
            if arm=='trigger' and mode==0:
                pulse=next(x for x in ep['pulses'] if x['column']==0)
                action_index=(pulse['frame']-1)//4
                start=8*(action_index//2)
            assert start+16<len(frames)
            actual=ep['actions'][start//4:start//4+4]
            labels = [[ground.NAMES[game][p['column']] for p in ep['pulses']
                       if start + 4*j < p['frame'] <= start + 4*(j+1)] for j in range(4)]
            rule_input=[dict(kind='recorded',input=dict(rule=ep['rule'],actions=actual[j:j+2]),
                             expected_events=labels[j:j+2]) for j in (0,2)]
            clip=np.stack([np.asarray(f) for f in frames[start:start+17]])
            key=(arm,mode)
            arms[key]=(clip,actual,rule_input)
            if game=='ruins':
                centers[key]=[games.navigation.center(games.navigation.transform(g,layout['orientation'])) for g in layout['gates']]
            elif game=='marsh':
                centers[key]=[tuple(np.rint(np.array(p)*256).astype(int)) for p in ep['observed_xy'][start:start+17]]
            else:
                commands=layout['commands'].copy()
                if arm=='wait':commands[layout['primary']]='wait'
                plan=games.classic.world.shot(game,layout['variant'],'v2',spec=layout,commands=commands,rule_mode=mode)
                field='npc' if game=='cloister' else 'q'
                positions=[plan['frames'][n][field] for n in ep['source_indices'][start:start+17]]
                centers[key]=[(round(x*256),round(55+y*146)) for x,y in positions]
    first=arms['trigger',0][0][0]
    assert all(np.array_equal(v[0][0],first) for v in arms.values())
    for arm in ('trigger','wait'):
        assert arms[arm,0][1]==arms[arm,1][1]
    commands=arms['trigger',0][1];omitted=arms['wait',0][1]
    delta=[j for j in range(4) if commands[j]!=omitted[j]]
    assert delta==[action_index-start//4] and omitted[delta[0]]['move'] in ('wait','stay')
    assert omitted[delta[0]]['button']=='none'
    return start,4*(action_index+1)-start,arms,centers


def object_regions(game, centers, t):
    box={'ruins':(12,12,12),'marsh':(11,23,2),'garden':(6,5,5),'freight':(11,19,2),
         'ferry':(20,21,5),'cloister':(11,23,3)}[game]
    w,up,down=box
    positions={p for path in centers.values() for p in (path if game=='ruins' else [path[t]])}
    regions=[]
    for x,y in sorted(positions):
        mask=np.zeros((256,256),bool)
        mask[max(0,y-up):min(256,y+down+1),max(0,x-w):min(256,x+w+1)]=True
        regions.append(mask)
    return regions


def judge(templates, regions):
    tests={}
    for i,own in enumerate(templates):
        tests[i]=[]
        for j,alt in enumerate(templates):
            if i==j:continue
            difference=np.abs(own-alt).max(-1)>25
            distinguish=[]
            for region in regions:
                mask=difference&region
                if mask.sum()<12:continue
                a,b=own[mask],alt[mask]
                distinguish.append((mask,a,b,np.abs(a-b).mean()))
            if not distinguish:return None
            tests[i].extend(distinguish)
    def classify(image):
        labels=[]
        for i,checks in tests.items():
            matches=[]
            for mask,a,b,scale in checks:
                pixels=image[mask].astype(np.float32)
                err=np.abs(pixels-a).mean();other=np.abs(pixels-b).mean()
                matches.append(err<.65*scale and other-err>.15*scale)
            if all(matches):labels.append(('A','B','wait')[i])
        assert len(labels)<=1
        return labels[0] if labels else 'unclear'
    return classify


def reference(game,layout):
    start,event,arms,centers=intervention(game,layout)
    # Score navigation on arrival. For other games use the latest frame where recordings distinguish all outcomes.
    times=[event] if game in ('ruins','marsh') else range(16,event-1,-1)
    expected={('trigger',0):'A',('trigger',1):'B',('wait',0):'wait',('wait',1):'wait'}
    for t in times:
        regions=object_regions(game,centers,t)
        templates=[arms[key][0][t].astype(np.float32) for key in [('trigger',0),('trigger',1),('wait',0)]]
        classify=judge(templates,regions)
        if classify and all(classify(arms[key][0][t])==label for key,label in expected.items()):
            return start,t,arms,classify
    return start,None,arms,None


@torch.inference_mode()
def run(step,check,rescore=False):
    import joint
    from six_game_event_review import PRIMARY, movie
    from test_video_review import ReviewModel
    root=RUN/f'audit-{step:06d}';assert (root/'replayed-training-events.json').is_file()
    dest=root/'six-game-trigger-vs-wait';dest.mkdir(exist_ok=True)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    if not (check or rescore):
        joint.cuda=lambda _:torch.device('cuda:0')
        for i,gb in enumerate((3.4,3.7)):
            torch.cuda.set_per_process_memory_fraction(gb*2**30/torch.cuda.get_device_properties(i).total_memory,i)
        data=Recordings(None)
        net=ReviewModel(RUN/'checkpoints'/f'step-{step:06d}',data.labels)
        codec=joint.Codec(torch.device('cuda:1'));codec.vae.model.requires_grad_(False).eval()
    result={}
    for split,indices in [('expanded',(3,14,25,36)),('val',(0,2,4,6))]:
        folder=dest/split;folder.mkdir(exist_ok=True)
        result[split]={}
        for game in PRIMARY:
            records=[]
            for index in indices:
                group,layout=source_layout(game,split,index)
                path=folder/(group+'.json')
                if not (check or rescore) and path.is_file() and json.loads(path.read_text()).get('separate_regions'):
                    records.append(json.loads(path.read_text()));continue
                start,t,arms,classify=reference(game,layout)
                record=dict(group=group,start=start,scored_frame=t,calibrated=classify is not None,separate_regions=True,
                            commands={arm:arms[arm,0][1] for arm in ('trigger','wait')})
                if not check and classify:
                    for arm in ('trigger','wait'):
                        out=folder/(group+'-'+arm+'.mp4')
                        if not out.is_file():
                            if rescore:raise FileNotFoundError(out)
                            clips=[]
                            for mode in (0,1):
                                truth,_,rows=arms[arm,mode]
                                pred=movie(net,codec,rows[0],rows[1],truth[0])
                                clips.append((truth[1:],pred))
                            part=out.with_suffix('.tmp.mp4')
                            write_movie(part,clips);part.replace(out)
                        frame=video(out)[t-1]
                        labels=[]
                        for mode in (0,1):
                            gold,pred=np.split(frame[mode*256:(mode+1)*256],2,axis=1)
                            expected=('A','B')[mode] if arm=='trigger' else 'wait'
                            assert classify(gold)==expected,(group,arm,mode)
                            labels.append(classify(pred))
                        record[arm]=labels
                if not check:jsonout(record,path)
                records.append(record)
            valid=[r for r in records if r['calibrated']]
            summary=dict(calibrated=len(valid),attempted=len(records))
            if not check:
                a=[r['trigger']==['A','B'] for r in valid];b=[r['wait']==['wait','wait'] for r in valid]
                summary.update(trigger=sum(a),wait=sum(b),both=sum(x and y for x,y in zip(a,b)))
            result[split][game]=summary;print(split,game,summary,flush=True)
    jsonout(result,dest/('reference-check.json' if check else 'summary.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int);parser.add_argument('--check',action='store_true')
    parser.add_argument('--rescore',action='store_true')
    args=parser.parse_args();run(args.step,args.check,args.rescore)
