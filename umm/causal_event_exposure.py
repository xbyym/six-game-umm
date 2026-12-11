"""Reconstruct supervised targets versus context-only appearances in the causal continuation."""
import argparse
from collections import Counter
import json
import random
from statistics import median

from causal_event_train import Episodes, OUTPUT
from simple_event_data import Recordings
from six_game_boundary_review import outcomes
from train_understanding import jsonout


RULE_EVENTS = {
    'ferry': ('渡船驶向旗帜一侧', '渡船驶向旗帜对侧'),
    'freight': ('铁箱拉近', '铁箱推远'),
    'garden': ('水流向手柄一侧', '水流向手柄对侧'),
    'marsh': ('顺箭头漂移', '逆箭头漂移'),
    'cloister': ('巡游者靠近铃声', '巡游者远离铃声'),
    'ruins': ('金门打开', '紫门打开'),
}


def rule_event(row):
    names = {e['name'] for action in row['target']['actions'] for e in action['events']}
    matches = names.intersection(RULE_EVENTS[row['game']])
    if len(matches) > 1:
        raise ValueError(f"Ambiguous rule event in {row['id']}")
    return next(iter(matches), None)


def measure(step):
    cfg=json.loads((OUTPUT/'config.json').read_text())
    logged={r['step']:r for r in map(json.loads,(OUTPUT/'train.jsonl').read_text().splitlines())}
    assert step in logged
    schedule={r['from_step']:r['blocks_per_rank'] for r in cfg['batch_history']}
    data=Episodes(Recordings(None),'train')
    replay=[data.rows[k] for k in cfg['fit_ids']]
    targets,history=Counter(),Counter()
    total_examples=total_blocks=0
    for update in range(cfg['start']+1,step+1):
        if update in schedule:budget=schedule[update]
        count=blocks=0
        for rank in range(cfg['world_size']):
            rng=random.Random(231103+97*update+rank)
            rows=data.sample(rng,budget,replay)
            for row in rows:
                key=row['id']
                targets[key]+=1
                prefix=data.prefixes[key]
                history.update(r['id'] for r in prefix)
                blocks+=1+len(prefix)
            count+=len(rows)
        total_examples+=count;total_blocks+=blocks
        if update in logged:
            assert (count,blocks)==(logged[update]['examples'],logged[update]['blocks']),update
    assert sum(targets.values())==total_examples and sum(history.values())==total_blocks-total_examples
    name='six-game-events' if (OUTPUT/f'audit-{step:06d}/six-game-events/train/persistence.json').is_file() else 'six-game-validation'
    audit=OUTPUT/f'audit-{step:06d}'
    flags=outcomes(audit/name/'train')
    results={}
    for game,cases in flags.items():
        ids=[k for k in data.prefixes if data.rows[k]['game']==game]
        # Restrict counts to blocks that supervise the rule's visible consequence.
        # A balanced count of unrelated movement blocks would not answer this question.
        by_event={}
        for key in ids:
            row=data.rows[key]
            event=rule_event(row)
            if event is None:
                continue
            rule=row['source']['episode'].rsplit('-r',1)[1]
            stats=by_event.setdefault(rule,{}).setdefault(event,dict(available=0,draws=0,unique=0))
            stats['available']+=1
            stats['draws']+=targets[key]
            stats['unique']+=int(targets[key]>0)
        layouts=[]
        for key,ok in cases.items():
            row=data.rows[key];ep=row['source']['episode'].rsplit('-r',1)[0];start=row['source']['frame']
            keys=[ep+f'-r{j}-f{start+delta:02d}' for j in (0,1) for delta in (0,8)]
            layouts.append(dict(id=key,passed=ok,target_draws=[targets[k] for k in keys],
                                context_appearances=[history[k] for k in keys]))
        results[game]=dict(available=len(ids),direct_unique=sum(targets[k]>0 for k in ids),
                           context_only=sum(targets[k]==0 and history[k]>0 for k in ids),
                           unseen=sum(k not in targets and k not in history for k in ids),
                           total_draws=sum(targets[k] for k in ids),median_target_draws=median(targets[k] for k in ids),
                           rule_event_targets=by_event,evaluated_layouts=layouts)
    report=dict(step=step,first_update=cfg['start']+1,verified_logged_updates=sum(cfg['start']<i<=step for i in logged),
                total_supervised_examples=total_examples,total_blocks_including_context=total_blocks,
                unique_supervised=len(targets),available=len(data.prefixes),games=results,
                fixed_training_cases={r['id']:dict(target_draws=targets[r['id']],context_appearances=history[r['id']])
                                      for r in replay})
    jsonout(report,audit/'causal-training-exposure.json')
    print(step,len(targets),len(data.prefixes),total_examples,total_blocks,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    measure(parser.parse_args().step)
