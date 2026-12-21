"""Compile a held-out relighting of the exact same 5,760 understanding prompts."""
from make_photo import *
assert SHIFT
def check():
 src=S.parent/'data'
 assert sha((src/'blind.npz').read_bytes())==sha((S/'data/blind.npz').read_bytes())
 assert sha((src/'blind.jsonl').read_bytes())==sha((W/'blind.jsonl').read_bytes())
 old=set((src/'new.sha256').read_text().splitlines()+(src/'dev.sha256').read_text().splitlines())
 for uid,hh in map(json.loads,open(src/'strict-frame-hashes.jsonl')):
  if uid.startswith(('train','val')):old.update(hh)
 data=read('blind')
 assert len(data)==5760
 out=np.lib.format.open_memmap(T/'blind.partial',mode='w+',dtype='uint8',shape=(len(data),640,640,3))
 def one(i):
  name=data[i]['image']
  a,b=[json.loads((p/'semantics'/(name+'.json')).read_bytes())for p in [T.parent,T]]
  assert a['id_sha256']==b['id_sha256'] and a['scene']==b['scene'] and a['mask'][0]==b['mask'][0]
  src,dst=[cv2.imread(str(p/'images'/(name+'.jpg')))for p in [T.parent,T]]
  assert dst.dtype==np.uint8 and src.shape==dst.shape==(640,640,3)
  assert sha((T/'images'/(name+'.jpg')).read_bytes())==b['mask'][1]
  h=sha(dst)
  assert h not in old
  out[i]=dst[:,:,::-1]
  return h,float(cv2.absdiff(src,dst).mean())
 cv2.setNumThreads(1)
 with cf.ThreadPoolExecutor(14)as pool:result=list(pool.map(one,range(len(data))))
 hashes,errors=zip(*result)
 assert len(set(hashes))==len(hashes) and min(errors)>3.
 out.flush();del out
 (T/'blind.partial').replace(T/'blind.npy')
 write(S/'data/blind.sha256',('\n'.join(hashes)+'\n').encode())
 cert=dict(images=len(hashes),unchanged_semantic_rasters=len(hashes),overlap=0,channel_mae=np.quantile(errors,[0,.05,.5,.95,1]).tolist(),labels=sha((src/'blind.npz').read_bytes()),hashes=sha((S/'data/blind.sha256').read_bytes()))
 save(S/'data/shift-blind.json',cert)
 print('Verified blind lighting test',cert,flush=True)
if __name__=='__main__':check()
