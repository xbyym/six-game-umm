"""Build two-action visual grounding supervision on the six-game recordings."""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

NAMES = {
    'ruins': ['踩中纹章', '金门打开', '紫门打开', '穿过闸门', '通行受阻', '到达出口'],
    'marsh': ['踏入水涡', '顺箭头漂移', '逆箭头漂移', '到达系缆桩', '通行受阻', '到达码头'],
    'cloister': ['放出铃铛', '巡游者靠近铃声', '巡游者远离铃声', '栅门打开', None, '离开回廊'],
    'freight': ['启动磁铁', '铁箱拉近', '铁箱推远', '输送带启动', '开始发货', '货物送达'],
    'garden': ['转动水阀', '水流向手柄一侧', '水流向手柄对侧', '幼苗开花', '采下花朵', '完成收获'],
    'ferry': ['升旗', '渡船驶向旗帜一侧', '渡船驶向旗帜对侧', '渡船靠泊', '登船', '载人离岸'],
}
STATION = dict(ruins='纹章', marsh='水涡', cloister='投铃地砖', freight='磁座', garden='水阀', ferry='旗杆')
BUTTON = dict(cloister='use_item', freight='use_item', garden='interact', ferry='interact')
NAV = {'ruins','marsh'}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def read(path):
    return json.loads(path.read_text())


def point(xy):
    return [round(v*256) for v in xy]


def xy_data(game, layout):
    """Visible prop points may be offset from the floor cell used for interaction."""
    import navigation as nav
    import game_world as world
    if game in NAV:
        screen = lambda p: list(nav.center(nav.transform(p,layout['orientation'])))
        station = screen(layout['station'])
        objects = {STATION[game]: station}
        if game == 'ruins':
            objects.update({n:screen(p) for n,p in zip(('金门','紫门'),layout['gates'])})
        else:
            objects['终点黄旗'] = screen(layout['exits'][0])
        return station, objects
    def world_point(cell, dx=0, dy=0):
        x,y = world.xy(cell, layout)
        return [round((round(x*672)+dx)*256/672), round(55+(round(y*384)+dy)*146/384)]
    cell = layout['switch']
    offset = dict(freight=(19,-21), cloister=(0,0), garden=(19,-34), ferry=(19,-20))[game]
    objects = {STATION[game]:world_point(cell,*offset)}
    if game=='cloister':
        objects.update({'紫色踏板':world_point((layout['receiver'],2)), '栅门':world_point(layout['goal'],0,-36)})
    elif game=='freight':
        objects.update({'装货区踏板':world_point((layout['receiver'],2)), '发货控制台':world_point(layout['goal'],0,-20)})
    elif game=='garden':
        objects['有幼苗的花畦'] = world_point((layout['receiver'],2),0,7)
    else:
        spots=sorted((world_point((u,2.8),0,12) for u in (2,6)),key=lambda p:p[0])
        objects.update(zip(('左侧泊位','右侧泊位'),spots))
    return world_point(cell), objects


def make_target(episode, layout, start, objects, station, actor_mask):
    g=episode['game']
    xy=[point(p) for p in episode['observed_xy']]
    # In the maritime game the simulated character touches the vortex halfway through the move.
    def on_station(p):
        return max(abs(a-b) for a,b in zip(p,station))<=1
    points=[]
    for name,(x,y) in objects.items():
        occluded = bool(actor_mask[y,x]>24) if actor_mask is not None else False
        points.append(dict(name=name, xy=[x,y], use_for_point_loss=not occluded))
    points.append(dict(name='人物脚点', xy=xy[start], use_for_point_loss=True))
    action_targets=[]
    pulses=episode['pulses']
    opened={p['column'] for p in pulses if p['frame']<=start}
    for t in (start,start+4):
        action=episode['actions'][t//4]
        current=[p for p in pulses if t<p['frame']<=t+4]
        cols={p['column'] for p in current}
        old_active=bool(episode['states'][t][0])
        before=on_station(xy[t])
        entered=any(not on_station(xy[f-1]) and on_station(xy[f]) for f in range(t+1,t+5))
        button_ok=action['button']==BUTTON[g] if g in BUTTON else None
        interaction=entered if g in NAV else before and button_ok
        assert (interaction and not old_active)==(0 in cols),(episode.get('id'),t,interaction,current)
        if 'events' in episode:
            assert cols=={j for j,v in enumerate(episode['events'][t//4]) if v}
        opened.update(cols)
        end=episode['states'][t+4]
        if g=='ruins':
            assert not {1,2}.issubset(opened) and bool({1,2}&opened)==bool(end[0])
            if 0 in cols: assert 1+(layout['color']^episode['mode']) in cols
            states=dict(金门已开=1 in opened,紫门已开=2 in opened,已穿门=bool(end[2]),已通关=bool(end[3]))
        elif g=='marsh':
            states=dict(水涡已触发=bool(end[0]),已到系缆桩=bool(end[2]),已上岸=bool(end[3]))
        else:
            states=dict(zip(('机关已启动','机关响应已到位','后续机制已生效','已完成'),map(bool,end)))
        action_targets.append(dict(player_foot_after=xy[t+4],on_station_before=before,
            entered_station=entered,on_station_after=on_station(xy[t+4]),required_button_pressed=button_ok,
            operated_station=interaction,new_activation=0 in cols,
            events=[dict(name=NAMES[g][p['column']],frame_in_action=p['frame']-t) for p in current],
            state_after=states))
    result=dict(points=points,station_name=STATION[g],actions=action_targets)
    if g=='ruins':result['rune_color']=('金','紫')[layout['color']]
    return result


class Images:
    def __init__(self, out):
        self.out=out
        self.known=set()
    def save(self, rgb):
        key=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        path=Path('images')/key[:2]/(key+'.png')
        if key not in self.known:
            dest=self.out/path
            dest.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb).save(dest, compress_level=2)
            self.known.add(key)
        return path.as_posix()


def regular_rows(root, source, images):
    g=source['game']; folder=root/'dataset-v2'/'groups'/source['group']
    spec=read(folder/('opposite-berth-spec.json' if source['case']=='opposite_berth' else 'spec.json'))
    assert source['geometry_hash']==spec['geometry_hash']
    layout=spec['layout']; station,objects=xy_data(g,layout)
    cache=root/'grounding-pixels-v2'/source['id']
    rgb=np.load(cache/'rgb.npy',mmap_mode='r')
    assert hashlib.sha256(rgb).hexdigest()==source['decoded_rgb_sha256'],source['id']
    mask=np.load(cache/'mask.npy',mmap_mode='r')
    for start in range(0,48,8):
        yield dict(id=f"{source['id']}-f{start:02}", group=source['group'], game=g, kind='recorded',
            input=dict(image=images.save(rgb[start]),rule=source['rule'],actions=source['actions'][start//4:start//4+2]),
            target=make_target(source,layout,start,objects,station,mask[start]),
            source=dict(episode=source['id'],frame=start,geometry_hash=spec['geometry_hash']))


def rune_rows(root, source, images):
    import navigation as nav
    spec=read(root/'dataset-v2'/'groups'/source['group']/'spec.json')
    layout=spec['layout']
    contact=next(p['frame'] for p in source['pulses'] if p['column']==0)
    foot=point(source['observed_xy'][contact-4])
    player=next(p for p in layout['floor'] if list(nav.center(nav.transform(p,layout['orientation'])))==foot)
    rune=tuple(layout['station'])
    delta=tuple(b-a for a,b in zip(player,rune))
    step=nav.VEC[delta]
    forbidden=set(map(tuple,layout['gates']+layout['exits']+[player,layout['station']]))
    spare=min((tuple(v) for v in layout['floor'] if tuple(v) not in forbidden),
              key=lambda p:(sum(abs(a-b) for a,b in zip(p,player)),p))
    assert player!=list(rune)
    for location,cell in [('on_path',rune),('off_path',spare)]:
        for color in (0,1):
            for mode in (0,1):
                for script,cmds in [('first',[step,'wait']),('second',['wait',step]),('wait',['wait','wait'])]:
                    lab=dict(layout,initial=player,station=cell,color=color,choices=[cmds]*3)
                    frames,meta=nav.episode('ruins',lab,'route1',mode)
                    assert len(frames)==9
                    meta['mode']=mode
                    rule=('踩到纹章，打开同色门。','踩到纹章，打开异色门。')[mode]
                    st,objs=xy_data('ruins',lab)
                    # The player can overlap the new station visually from a neighboring cell.
                    clean=nav.decorate(lab)
                    bg=nav.render_frame(clean,lab,nav.transform(player,lab['orientation']),False,-1,0,None,False,False,False,show_player=False)
                    diff=np.max(np.abs(np.asarray(frames[0],dtype='int16')-np.asarray(bg,dtype='int16')),axis=-1)
                    mask=(diff>1).astype('uint8')*255
                    y=make_target(meta|{'game':'ruins'},lab,0,objs,st,mask)
                    active=[j for j,a in enumerate(y['actions']) if a['new_activation']]
                    assert active==([] if location=='off_path' or script=='wait' else [0 if script=='first' else 1])
                    yield dict(id=f"{source['group']}-{location}-c{color}-r{mode}-{script}",group=source['group'],
                        game='ruins',kind='controlled',input=dict(image=images.save(np.array(frames[0])),rule=rule,actions=meta['actions']),
                        target=y,source=dict(location=location,color=color,rule_mode=mode,script=script,geometry_hash=spec['geometry_hash']))


def button_rows(root, source, images):
    import classic
    game=source['game']
    spec=read(root/'dataset-v2'/'groups'/source['group']/'spec.json')
    home=spec['layout']['switch']
    right=BUTTON[game]
    wrong='use_item' if right=='interact' else 'interact'
    for location,initial in [('at_switch',tuple(home)),('away',(home[0],home[1]+1))]:
        start_image=None
        for mode in (0,1):
            for script,commands in [('first',[right,'wait']),('second',['wait',right]),('wrong',[wrong,'wait'])]:
                layout=dict(spec['layout'],initial=initial,switch=tuple(home),
                            goal=tuple(spec['layout']['goal']),commands=commands)
                frames,meta=classic.episode(game,layout,'full',mode)
                rgb=np.array(frames[0])
                if start_image is None:
                    start_image=images.save(rgb)
                    clean,_=classic.episode(game,layout,'full',mode,show_player=False)
                    mask=(np.max(np.abs(rgb.astype('int16')-np.array(clean[0],dtype='int16')),axis=-1)>1).astype('uint8')*255
                else:
                    assert start_image==images.save(rgb)
                station,objects=xy_data(game,layout)
                target=make_target(meta|{'game':game},layout,0,objects,station,mask)
                active=[j for j,a in enumerate(target['actions']) if a['new_activation']]
                assert active==([] if location=='away' or script=='wrong' else [0 if script=='first' else 1])
                rule=meta['rule'].split('。')[0]+'。'
                yield dict(id=f"{source['group']}-{location}-r{mode}-{script}",group=source['group'],
                           game=game,kind='button_control',input=dict(image=start_image,rule=rule,actions=meta['actions']),
                           target=target,source=dict(location=location,rule_mode=mode,script=script,geometry_hash=spec['geometry_hash']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulator'))
    out=args.output;out.mkdir(parents=True,exist_ok=True);images=Images(out)
    counts=Counter();groups=defaultdict(set);splits={};image_split={};controls=defaultdict(set)
    for split in ('train','val'):
        with (out/(split+'.jsonl')).open('w') as dest:
            for line in (args.source/'dataset-v2'/'episodes.jsonl').open():
                row=json.loads(line)
                if row['split']!=split:continue
                group=row['group']
                assert splits.setdefault(row['geometry_hash'],split)==split
                groups[split,row['game']].add(group)
                samples=regular_rows(args.source,row,images)
                if row['game']=='ruins' and row['case']=='route1' and row['mode']==0:
                    from itertools import chain
                    samples=chain(samples,rune_rows(args.source,row,images))
                if row['game'] in BUTTON and row['case']=='full' and row['mode']==0:
                    from itertools import chain
                    samples=chain(samples,button_rows(args.source,row,images))
                for s in samples:
                    assert set(s['input'])=={'image','rule','actions'} and len(s['input']['actions'])==2
                    im=s['input']['image']
                    assert image_split.setdefault(im,split)==split,(split,s['id'])
                    if s['kind']=='controlled':
                        c=s['source'];controls[group,c['location'],c['color']].add(im)
                    counts[split,s['kind']]+=1
                    dest.write(dump(s)+'\n')
        print(split,dict(counts),flush=True)
    assert all(len(imgs)==1 for imgs in controls.values())
    assert all(len({next(iter(controls[g,loc,c])) for loc in ('on_path','off_path') for c in (0,1)})==4 for g in {a for a,b,c in controls})
    summary=dict(blocks={s:{k:counts[s,k] for k in ('recorded','controlled','button_control')} for s in ('train','val')},
        groups={s:{g:len(groups[s,g]) for g in NAMES} for s in ('train','val')},
        images=len(images.known),image_overlap=0,geometry_hash_overlap=0,
        control_design='24 per layout, 2 station positions x 2 rune colors x 2 rules x 3 action orders; exact shared initial RGB within each position/color.',
        image_size=[256,256],coordinates='pixel (x,y), origin top left; point of mechanism versus foot contact cell are distinct',
        input_keys=['image','rule','actions'],validation='original held-out validation layouts; original test excluded')
    from references import build as write_point_queries
    summary['point_queries']=write_point_queries(out)
    (out/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(summary,flush=True)


if __name__=='__main__':main()
