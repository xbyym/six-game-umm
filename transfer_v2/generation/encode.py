"""Prepare frozen Wan targets and exact initial holds. No future frames in the input."""
from cache import *
def blocks():
 return list(map(json.loads,open(out/'blocks.jsonl')))
def getframe(r,k):
 base=OT if r.get('legacy') else TMP
 x=cv2.imread(str(base/'frames'/r['clip']/f"{8*r['block']+k}.jpg"))
 assert x.shape==(640,640,3)
 return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
def encode(vae,clip):
 x=(clip.permute(0,4,1,2,3).float()/127.5-1).bfloat16().contiguous()
 with torch.autocast('cuda',BF):z=vae.encode(x)[0].permute(0,2,3,4,1).bfloat16()
 assert z.shape==(len(x),3,40,40,48) and z.isfinite().all()
 return z
def holds(vae,raw):return encode(vae,raw[:,None].expand(-1,9,-1,-1,-1))
