from sample import *
import cv2,concurrent.futures as cf,shutil,time
cv2.setNumThreads(1)
seen=set()
for part in ['dev','new','blind']:
 rows=list(map(json.loads,open(W/(part+'.jsonl'))))
 records=np.load(S/'data'/(part+'.npz'))
 assert len(rows)==len(records['y'])
 bank=np.lib.format.open_memmap(T/(part+'.tmp'),mode='w+',dtype='uint8',shape=(len(rows),640,640,3))
 def read(i):
  r=rows[i];f=T/'images'/(r['image']+'.jpg')
  image=cv2.imread(str(f));assert image.shape==(640,640,3),str(f)
  bank[i]=image[:,:,::-1];return hashlib.sha256(image).hexdigest()
 with cf.ThreadPoolExecutor(16)as pool:hh=list(pool.map(read,range(len(rows))))
 print(part,len(hh),len(set(hh)),len(seen.intersection(hh)),flush=True)
 assert not seen.intersection(hh)
 seen.update(hh);bank.flush();del bank
 (T/(part+'.tmp')).replace(T/(part+'.npy'))
 shutil.copy(W/(part+'.jsonl'),S/'data')
 (S/'data'/(part+'.sha256')).write_text('\n'.join(hh)+'\n')
(T/'under.ready').touch()
