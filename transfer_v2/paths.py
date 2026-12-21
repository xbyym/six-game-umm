from pathlib import Path
import os,sys,time,json
ROOT=Path(__file__).resolve().parents[1]
TMP=Path(os.getenv('P',str(ROOT)))
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def savejson(o,f):
 f=Path(f);t=f.with_suffix('.new');t.write_text(json.dumps(o,ensure_ascii=False,indent=1));t.replace(f)
def progress(s):
 with (ROOT/'logs/progress.log').open('a') as f:print(time.strftime('%F %T'),s,file=f,flush=True)
