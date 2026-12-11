"""Make six checkpoint comparisons for the same unseen layouts, rules, actions and noise."""
import argparse
from runtime_paths import MEDIA
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN, Recordings
from six_game_review_media import encode
from test_video_review import FONT, GAMES, RULES


def comparison_frames(game,r,actions,old,new,labels):
    big=ImageFont.truetype(FONT,23);small=ImageFont.truetype(FONT,18)
    assert old.shape==new.shape==(4*len(actions),512,512,3)
    assert np.abs(old[:,:,:256].astype(float)-new[:,:,:256]).mean()<3
    split_label={'train':'训练','val':'验证','test':'测试'}[r['group'].split('-')[1]]
    frames=[]
    for i in range(len(old)):
        im=Image.new('RGB',(918,680),(23,25,30));d=ImageDraw.Draw(im)
        d.text((8,4),f"{GAMES[game]}    {split_label}布局 {r['group'].split('-')[-1]}     动作 {i//4+1}/{len(actions)}   {actions[i//4]}",
               font=big,fill='white')
        d.text((820,6),f'{(i+1)/4:.2f} 秒',font=small,fill='white')
        for c,label in enumerate(labels(i)):
            d.text((10+304*c,44),label,font=big,fill=(243,226,183) if c==0 else (170,216,238))
        for mode in (0,1):
            y=80+mode*299
            d.text((10,y),f"规则 {'AB'[mode]}    {RULES[game][mode]}",font=small,fill='white')
            for c,source in enumerate((old[i,:,:256],old[i,:,256:],new[i,:,256:])):
                tile=source[mode*256:(mode+1)*256]
                if game in ('freight','ferry','cloister','garden'):
                    tile=tile[37:219];size=(294,209)
                else:size=(266,266)
                pic=Image.fromarray(tile).resize(size,Image.Resampling.NEAREST)
                im.paste(pic,(6+c*304+(294-size[0])//2,y+28+(266-size[1])//2))
        frames.append(np.asarray(im))
    return np.stack(frames)


def export(previous, step):
    roots=[RUN/f'audit-{s:06d}/six-game-validation' for s in (previous,step)]
    selections=[json.loads((root/'selection.json').read_text()) for root in roots]
    assert selections[0]==selections[1]
    for root in roots:
        assert (root/'train/scores.json').is_file() and (root/'val/persistence.json').is_file()
    dest=MEDIA/f'six-games-validation-{previous}-{step}'
    dest.mkdir(parents=True,exist_ok=True)
    rows={r['id']:r for r in Recordings(None).splits['val']}
    reel=[]
    files=[]
    for game,ids in selections[0]['val'].items():
        for key in ids:
            r=rows[key];src=r['source']
            actions=phrases(r['input'])+phrases(rows[src['episode']+f"-f{src['frame']+8:02d}"]['input'])
            old,new=[video(root/'val'/(key+'.mp4')) for root in roots]
            frames=comparison_frames(game,r,actions,old,new,lambda _:('游戏录像',f'UMM {previous:,} 步',f'UMM {step:,} 步'))
            path=dest/(r['group']+'.mp4')
            encode(path,frames);files.append(path)
            if r['group'].endswith('-004'):
                reel.append(frames)
    assert len(reel)==6
    encode(dest/'six-games-validation-004.mp4',np.concatenate(reel))
    assert len(files)==48
    archive=dest/'all-48-validation-layouts.zip'
    part=archive.with_suffix('.partial')
    with zipfile.ZipFile(part,'w') as z:
        for path in files:
            z.write(path,path.name)
        z.write(roots[1]/'selection.json','selection.json')
        for root,tag in zip(roots,(previous,step)):
            for split in ('train','val'):
                for name in ('scores.json','persistence.json'):
                    z.write(root/split/name,f'{tag}/{split}/{name}')
    with zipfile.ZipFile(part) as z:
        assert z.testzip() is None and len(z.namelist())==57
    part.replace(archive)
    print(dest,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('previous',type=int);ap.add_argument('step',type=int)
    args=ap.parse_args();export(args.previous,args.step)
