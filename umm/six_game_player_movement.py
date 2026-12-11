"""Check arrival and departure at the ends of commanded moves using player-removed renders."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from check_bell_guard import video
from expand_event_layouts import games
from simple_event_data import RAW, RUN

DIRECTIONS={'up':(0,-1),'down':(0,1),'left':(-1,0),'right':(1,0)}
clear=Image.new('RGBA',(1,1))
class NoActor(games.classic.Painter):
    def frame(self,state,previous):
        actor=self.sprites['player']
        try:
            self.sprites['player']=clear
            return super().frame(state,previous)
        finally:
            self.sprites['player']=actor

def render(game,layout,mode):
    if game in ('ruins','marsh'):
        simulator=games.navigation
        render_args=(game,layout,'route1',mode)
        override=patch.object(simulator,'take',return_value=clear)
    else:
        simulator=games.classic
        render_args=(game,layout,'full',mode)
        override=patch.object(simulator,'Painter',NoActor)
    frames,ep=simulator.episode(*render_args)
    with override:
        backgrounds,_=simulator.episode(*render_args)
    return np.stack(list(map(np.asarray,frames))),np.stack(list(map(np.asarray,backgrounds))),ep

def distance(a,b):
    return np.abs(a.astype(np.int16)-b.astype(np.int16))

def relative_match(frame,positive,negative,mask):
    scale=distance(positive[mask],negative[mask]).mean()
    own=distance(frame[mask],positive[mask]).mean()/scale
    other=distance(frame[mask],negative[mask]).mean()/scale
    return bool(own<.65 and other-own>.15)

def nearby_match(frame, actor, background, mask, radius=8):
    """Allow a small translation of the reference sprite, comparing against the background at that site."""
    y,x=np.nonzero(mask)
    h,w=mask.shape
    oy,ox=np.mgrid[-radius:radius+1,-radius:radius+1]
    admissible=(ox*ox+oy*oy<=radius*radius)&(x.min()+ox>=0)&(x.max()+ox<w)&(y.min()+oy>=0)&(y.max()+oy<h)
    yy=y[None,:]+oy[admissible,None]
    xx=x[None,:]+ox[admissible,None]
    rendered,absent=frame[yy,xx],background[yy,xx]
    expected=actor[y,x][None]
    scale=distance(expected,absent).mean((1,2))
    own=distance(rendered,expected).mean((1,2))
    other=distance(rendered,absent).mean((1,2))
    return bool(((own<.65*scale)&(other-own>.15*scale)).any())

def measure(step,run=RUN):
    cv2.setNumThreads(1)
    dest=run/f'audit-{step:06d}/six-game-events'
    selection=json.loads((dest/'selection.json').read_text())
    codec_ref = RUN/'codec-reference/six-game-events'
    assert json.loads((codec_ref/'selection.json').read_text()) == selection
    report={}
    for split in ('train','test'):
        assert (dest/split/'persistence.json').exists()
        report[split]={}
        for game,keys in selection[split].items():
            cases=[]
            for key in keys:
                group,_,tail=key.rpartition('-r0-f')
                group=group.rsplit('-',1)[0]
                start=int(tail)
                layout=json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
                movie=video(dest/split/(key+'.mp4'))
                reference_video=video(codec_ref/split/(key+'.mp4'))
                for mode in (0,1):
                    recorded,generated=np.split(movie[:,mode*256:(mode+1)*256],2,axis=2)
                    reconstructed=reference_video[:,mode*256:(mode+1)*256,256:]
                    gold,empty,ep=render(game,layout,mode)
                    for i in range(4):
                        t0,t=start+i*4,start+i*4+4
                        cmd=ep['actions'][t0//4]['move']
                        if cmd not in DIRECTIONS:
                            continue
                        d=np.array(DIRECTIONS[cmd])
                        displacement=(np.array(ep['observed_xy'][t])-ep['observed_xy'][t0])*256
                        # Isolate voluntary, single-step motion from blocked moves and rule-induced drift.
                        if displacement@d<6 or abs(displacement@d[::-1])>3:
                            continue
                        if game=='marsh' and any(t0<p['frame']<=t and p['column'] in (0,1,2) for p in ep['pulses']):
                            continue
                        at=distance(gold[t],empty[t]).max(-1)>25
                        old=distance(gold[t0],empty[t0]).max(-1)>25
                        left=old & ~at & (distance(empty[t0],empty[t]).max(-1)<12)
                        at &= ~old
                        row=dict(id=key,mode=mode,action=i+1,move=cmd,expected_xy=ep['observed_xy'][t],
                                 previous_xy=ep['observed_xy'][t0],pixels=[int(at.sum()),int(left.sum())])
                        if min(at.sum(),left.sum())<12:
                            row['calibrated']=False
                        else:
                            def classify(im):
                                return [relative_match(im,gold[t],empty[t],at),
                                        relative_match(im,gold[t],gold[t0],left)]
                            prev=recorded[i*4-1] if i else gold[t0]
                            positive=classify(recorded[4*i+3])
                            frozen=classify(prev)
                            missing=classify(empty[t])
                            row.update(calibrated=all(positive) and not any(frozen) and not missing[0],
                                       recorded=positive,stationary=frozen,missing=missing,
                                       generated=classify(generated[4*i+3]),codec=classify(reconstructed[4*i+3]))
                            if row['calibrated']:
                                # Departure and the frozen/missing negative controls also apply with position tolerance.
                                assert not frozen[1] and not nearby_match(empty[t],gold[t],empty[t],at)
                                arrival,departed=row['generated']
                                row['within_8px']=departed and (arrival or nearby_match(generated[4*i+3],gold[t],empty[t],at))
                        cases.append(row)
            eligible=[r for r in cases if r['calibrated']]
            passed=sum(all(r['generated']) for r in eligible)
            report[split][game]=dict(attempted=len(cases),eligible=len(eligible),passed=passed,cases=cases)
            print(split,game,passed,len(eligible),len(cases),flush=True)
    path=dest/'commanded-player-movement.json'
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(report,indent=2));temp.replace(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    parser.add_argument('--run',type=Path,default=RUN)
    args=parser.parse_args()
    measure(args.step,args.run)
