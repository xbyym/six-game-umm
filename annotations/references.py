"""Same-picture, different-noun queries using only labeled visible points."""
import argparse
import json
from collections import Counter
from pathlib import Path


def query_rows(row):
    x=row['input'];t=row['target']
    for p in t['points']:
        if p['use_for_point_loss']:
            name=p['name']
            yield f'在这张画面中指出{name}的位置。',dict(visible=True,xy=p['xy'])
    if row['game'] in ('ruins','marsh'):
        absent='水涡' if row['game']=='ruins' else '纹章'
        yield f'在这张画面中指出{absent}的位置。',dict(visible=False,xy=None)
    if 'rune_color' in t and any(p['name']=='纹章' and p['use_for_point_loss'] for p in t['points']):
        yield '地上纹章是什么颜色？',dict(color=t['rune_color'])


def build(root):
    summary={}
    for split in ('train','val'):
        seen=set();counts=Counter();known={}
        with (root/('points_'+split+'.jsonl')).open('w') as dest:
            for line in (root/(split+'.jsonl')).open():
                row=json.loads(line);x=row['input']
                for question,answer in query_rows(row):
                    key=x['image'],question
                    if key in seen:
                        if known[key]!=answer:raise ValueError((row['id'],key,known[key],answer))
                        continue
                    known[key]=answer;seen.add(key)
                    counts['color' if 'color' in answer else 'visible' if answer['visible'] else 'absent']+=1
                    q=dict(source_id=row['id'],game=row['game'],input={**x,'question':question},target=answer)
                    dest.write(json.dumps(q,ensure_ascii=False,separators=(',',':'))+'\n')
        summary[split]=dict(counts)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dir',type=Path);args=ap.parse_args()
    print(build(args.dir))
