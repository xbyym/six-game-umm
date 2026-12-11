"""Publish the matched test clips, with visible rule and action labels, and a six-game reel."""
import argparse
from runtime_paths import MEDIA
import json
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_bell_guard import video
from native_features import phrases
from simple_event_audit import FFMPEG
from simple_event_data import RUN,Recordings
from test_video_review import FONT,GAMES,RULES


def encode(path, frames):
    h,w=frames.shape[1:3]
    part=path.with_suffix('.tmp.mp4')
    subprocess.run([FFMPEG,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
                    '-r','4','-i','-','-c:v','libx264','-threads','1','-crf','16','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(part)],input=frames.tobytes(),check=True)
    part.replace(path)


def labeled_frames(game,title,raw,commands,note=lambda i:'',model_name='UMM'):
    big=ImageFont.truetype(FONT,22);small=ImageFont.truetype(FONT,18)
    assert len(raw)==4*len(commands)
    canvas=[]
    for i,frame in enumerate(raw):
        im=Image.new('RGB',(648,716),(23,25,30));d=ImageDraw.Draw(im)
        d.text((10,5),title,
               font=big,fill='white')
        d.text((10,35),f"动作 {i//4+1}/{len(commands)}   {commands[i//4]}{note(i)}",font=small,fill=(196,206,214))
        d.text((550,35),f'{(i+1)/4:.2f} 秒',font=small,fill=(196,206,214))
        for col,label in enumerate(('游戏录像',f'{model_name} 生成')):
            d.text((10+col*320,60),label,font=big,fill=(240,225,184) if col==0 else (166,214,239))
        for j in (0,1):
            top=94+j*309
            d.text((10,top),f"规则 {'AB'[j]}    {RULES[game][j]}",font=small,fill='white')
            for col in (0,1):
                tile=frame[j*256:(j+1)*256,col*256:(col+1)*256]
                if game in ('cloister','freight','garden','ferry'):
                    tile=tile[37:219];size=(312,222)
                else:size=(276,276)
                pic=Image.fromarray(tile).resize(size,Image.Resampling.NEAREST)
                im.paste(pic,(6+320*col+(312-size[0])//2,top+27+(276-size[1])//2))
        canvas.append(np.asarray(im))
    return np.stack(canvas)


def export(step, *, run=RUN, model_name='UMM', destination=None, heldout='test'):
    from six_game_boundary_review import outcomes
    from six_game_event_scores import score_persistence

    audit_name,split_label={'test':('six-game-events','测试'),'val':('six-game-validation','验证')}[heldout]
    root=run/f'audit-{step:06d}'/audit_name
    selection=json.loads((root/'selection.json').read_text())[heldout]
    for split in ('train',heldout):
        if not (root/split/'persistence.json').is_file():
            score_persistence(root,split)
    flags=outcomes(root/heldout)
    measurements=[root/'bell-and-landing-positions.json',root/'crate-and-water-positions.json']
    calibrated=all(p.is_file() for p in measurements)
    if calibrated:
        objects=json.loads(measurements[0].read_text())['splits'][heldout]
        objects.update(json.loads(measurements[1].read_text())[heldout])
        for game,group in objects.items():
            assert {c['id'] for c in group['cases']}==flags[game].keys()
            for case in group['cases']:
                assert flags[game][case['id']]==case['strict']
                flags[game][case['id']]=case['both'] if case['calibrated'] else None
    rows={r['id']:r for r in Recordings(None).splits[heldout]}
    dest=destination if destination is not None else MEDIA/f'six-games-{step}'
    dest.mkdir(parents=True,exist_ok=True)
    reel=[];examples=[];files=[]
    for game,ids in selection.items():
        selected=[next((k for k in ids if flags[game][k]==value),None) for value in (True,False)]
        examples_for_game={}
        for key in ids:
            raw=video(root/heldout/(key+'.mp4'))
            row=rows[key];src=row['source']
            next_row=rows[src['episode']+f"-f{src['frame']+8:02d}"]
            commands=phrases(row['input'])+phrases(next_row['input'])
            title=f"{GAMES[game]}    {split_label}布局 {row['group'].split('-')[-1]}    {model_name} {step:,} 步"
            frames=labeled_frames(game,title,raw,commands,model_name=model_name)
            path=dest/(row['group']+'.mp4')
            encode(path,frames);files.append(path)
            if row['group'].endswith('-004'):reel.append(frames)
            if key in selected:
                status='两条规则均通过' if flags[game][key] else '未通过'
                if not calibrated:status='严格像素评分 · '+status
                examples_for_game[key]=labeled_frames(game,title+'    '+status,raw,commands,model_name=model_name)
        examples.extend(examples_for_game[k] for k in selected if k is not None)
    assert len(files)==48 and len(reel)==6
    encode(dest/f'six-games-{heldout}-004.mp4',np.concatenate(reel))
    encode(dest/f'six-games-{heldout}-examples.mp4',np.concatenate(examples))
    archive=dest/f'all-48-{heldout}-layouts.zip'
    part=archive.with_suffix('.partial')
    with zipfile.ZipFile(part,'w') as z:
        for f in files:z.write(f,f.name)
        for s in ('train',heldout):
            z.write(root/s/'scores.json',s+'-scores.json')
            z.write(root/s/'persistence.json',s+'-persistence.json')
        z.write(root/'selection.json','selection.json')
        if calibrated:
            for p in measurements:z.write(p,p.name)
    with zipfile.ZipFile(part) as z:
        assert z.testzip() is None and len(z.namelist())==53+2*calibrated
    part.replace(archive)
    print(dest,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int)
    ap.add_argument('--qwen-run',type=Path,help='Render the matched test videos from a two-stage run.')
    ap.add_argument('--heldout',choices=('val','test'),default='test')
    args=ap.parse_args()
    if args.qwen_run is None:
        from six_game_event_review import wait_for_review_lock
        name='six-game-events' if args.heldout=='test' else 'six-game-validation'
        with (RUN/f'audit-{args.step:06d}'/name/'.media.lock').open('a') as lock:
            wait_for_review_lock(lock)
            export(args.step,heldout=args.heldout)
    else:
        export(args.step,run=args.qwen_run,model_name='Qwen 两阶段',heldout=args.heldout,
               destination=MEDIA/f'{args.qwen_run.name}-six-games-{args.step}')
