"""Score the pixels occupied by the thrown bell and moving guard against object-specific controls."""
import argparse
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from runtime_paths import RUNTIME as RAW, EXTRA, SIMULATOR
sys.path.insert(0, str(SIMULATOR))
import classic


def reference(group, case, mode, start, count):
    if '-extra-' in group:
        layout=json.loads((EXTRA/group/'layout.json').read_text())
    else:
        layout=json.loads((RAW/'dataset-v2/groups'/group/'spec.json').read_text())['layout']
    controls={k:[] for k in ('npc','bell')}
    transparent=Image.new('RGBA',(1,1))
    origin=np.array(classic.world.xy((0,0),layout))
    offset=np.array(classic.world.xy((.18,-.24),layout))-origin

    class WithControls(classic.Painter):
        def frame(self,state,prev):
            gold=super().frame(state,prev)
            if not hasattr(self,'guard_start'):
                self.guard_start=state['npc']
            for key,location,stationary_xy,anchor in [
                    ('npc','npc',self.guard_start,classic.sprite('npc')),
                    ('bell','q',np.asarray(state['p'])+offset,classic.sprite('bell'))]:
                sprite=self.sprites[key]
                try:
                    self.sprites[key]=transparent
                    missing=classic.to_square(super().frame(state,prev))
                    self.sprites[key]=anchor
                    frozen=classic.to_square(super().frame(dict(state,**{location:stationary_xy}),prev))
                finally:
                    self.sprites[key]=sprite
                displacement=np.linalg.norm((np.array(state[location])-stationary_xy)*[256,146])
                controls[key].append((np.asarray(missing),np.asarray(frozen),float(displacement)))
            return gold

    with patch.object(classic,'Painter',WithControls):
        frames,_=classic.episode('cloister',layout,case,mode)
    span=slice(start+1,start+count+1)
    gold=np.stack([np.asarray(im) for im in frames[span]])
    return gold,{k:v[span] for k,v in controls.items()}


def error(a,b,mask):
    return float(np.abs(a.astype('float32')-b)[mask].mean())


def classify(movie,gold,controls):
    result={}
    for k,sequence in controls.items():
        records=[]
        for i,(frame,ref,(missing,stationary,disp)) in enumerate(zip(movie,gold,sequence)):
            if disp<4:continue
            scores=[]
            for alt in (missing,stationary):
                mask=(np.abs(ref.astype('int16')-alt).max(-1)>25)
                if mask.sum()<12:break
                scores.append(error(frame,alt,mask)-error(frame,ref,mask))
            if len(scores)==2:
                records.append(dict(frame=i+1,margin_missing=round(scores[0],2),
                                    margin_stationary=round(scores[1],2),ok=min(scores)>2))
        result[k]=dict(passed=sum(x['ok'] for x in records),n=len(records),frames=records)
    return result


def video(path):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    while True:
        ok,bgr=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:raise IOError(path)
    return np.stack(frames)


def layout_scores(results):
    by_layout={}
    for row in results:
        layout,rule_frame=row['id'].rsplit('-r',1)
        mode,start=rule_frame.split('-f')
        pair=by_layout.setdefault((layout,start),{})
        if mode in pair:
            raise ValueError(('duplicate rule',row['id']))
        pair[mode]=row
    records=[]
    for (layout,start),pair in sorted(by_layout.items()):
        if set(pair)!={'0','1'}:
            raise ValueError(('missing rule partner',layout))
        record=dict(layout=layout,start=int(start))
        for obj,first,last in [('bell',1,8),('npc',9,16)]:
            per_rule=[{f['frame']:f['ok'] for f in r['generated'][obj]['frames'] if first<=f['frame']<=last}
                      for r in pair.values()]
            common=per_rule[0].keys() & per_rule[1].keys()
            if common:
                t=max(common)
                record[obj]=dict(frame=t,both=all(rule[t] for rule in per_rule))
        records.append(record)
    counts={}
    for required in [('bell',),('npc',),('bell','npc')]:
        eligible=[r for r in records if all(k in r for k in required)]
        counts['+'.join(required)]=dict(passed=sum(all(r[k]['both'] for k in required) for r in eligible),
                                       eligible=len(eligible))
    return dict(counts=counts,layouts=records)


def assess(folder):
    results=[]
    for path in sorted(folder.glob('cloister-*.mp4')):
        m=re.fullmatch(r'(cloister-(?:extra|train|val|test)-\d+)-([^-]+)-r0-f(\d+)',path.stem)
        if not m:raise ValueError(path)
        group,case,start=m.groups()
        if '-extra-' in group:case='full'
        movie=video(path)
        assert movie.shape[1:]==(512,512,3),movie.shape
        for mode in (0,1):
            gt,pred=np.split(movie[:,mode*256:(mode+1)*256],2,axis=2)
            gold,controls=reference(group,case,mode,int(start),len(movie))
            gt_score=classify(gt,gold,controls)
            pred_score=classify(pred,gold,controls)
            if any(s['passed']!=s['n'] for s in gt_score.values()):
                raise ValueError(('ground truth calibration',path,mode,gt_score))
            results.append(dict(id=path.stem.replace('-r0-',f'-r{mode}-'),calibration=gt_score,generated=pred_score))
    if not results:raise ValueError(('no review clips',folder))
    out=folder/'bell-guard-pixels.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    tmp.replace(out)
    if folder.name.startswith('all-bell-') or folder.name=='rollout-train-replay':
        summary=folder/'layout-scores.json'
        temp=summary.with_suffix('.tmp')
        temp.write_text(json.dumps(layout_scores(results),ensure_ascii=False,indent=2))
        temp.replace(summary)
    for k in ('bell','npc'):
        print(folder.name,k,sum(r['generated'][k]['passed'] for r in results),
              sum(r['generated'][k]['n'] for r in results))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('audit',type=Path)
    args=ap.parse_args()
    for split in ('train-fit','train-usual','val'):
        assess(args.audit/split)
