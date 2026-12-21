"""Acquire and verify a small collection of CC0 photogrammetric surface maps and light probes.
Only assets are stored. No renders, training examples, model calls or external data uploads.
"""
from pathlib import Path
import os,sys,subprocess as sp,json,hashlib,time
import concurrent.futures as cf
base=Path(os.environ['TMP2'])/'photo-assets'
ua='TransferTwo-Industrial3D/1.0 (noncommercial academic simulation materials)'
assets=('old_planks_02 dark_planks brown_planks_08 wood_floor_deck wood_table_worn rough_wood plywood '
        'concrete_floor_damaged_01 concrete_floor_02 chipped_concrete concrete_block_wall '
        'corrugated_iron worn_corrugated_iron painted_metal_shutter blue_metal_plate rusty_metal_02 '
        'denim_fabric_04 brown_leather gravel asphalt_03')
lights='gray_pier bell_park_pier docklands_01'
def get(url,location,md5=None):
    p=base/location;p.parent.mkdir(exist_ok=True,parents=True)
    def good(q):return q.is_file()and q.stat().st_size and (hashlib.md5(q.read_bytes()).hexdigest()==md5 if md5 else q.read_bytes().strip().startswith(b'{'))
    if not good(p):
        assert url.startswith(('https://api.polyhaven.com/','https://dl.polyhaven.org/','https://dl.polyhaven.com/'))
        t=p.with_suffix(p.suffix+'.tmp')
        task=sp.run(['curl','--max-time','65','-fsSL','--retry','2','-A',ua,url,'-o',str(t)])
        if task.returncode or not good(t):raise IOError((location,url))
        t.replace(p)
    return p
def files(task):
    name,fmt=task
    parent=get('https://api.polyhaven.com/files/'+name,'index/'+name+'.json')
    info=json.loads(parent.read_bytes())
    if fmt=='arm'and 'arm'not in info:fmt='Rough'
    spec=info[fmt]['1k']['hdr'if fmt=='hdri'else'jpg']
    item=spec['url'].split('/')[-1]
    p=get(spec['url'],'raw/'+item,spec['md5'])
    assert p.stat().st_size==spec['size']
    return dict(name=name,kind=fmt,filename=item,url=spec['url'],md5=spec['md5'],bytes=spec['size'],sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    for t in ['textures','hdris']:get('https://api.polyhaven.com/assets?t='+t,'index/'+t+'.json')
    for name in assets.split()+lights.split():get('https://api.polyhaven.com/files/'+name,'index/'+name+'.json')
    inputs=[(name,m)for name in assets.split()for m in ['Diffuse','nor_gl','arm']]+[(name,'hdri')for name in lights.split()]
    results=[]
    with cf.ThreadPoolExecutor(3)as pool:
        jobs=[pool.submit(files,x)for x in inputs]
        for it,job in zip(inputs,jobs):
            try:r=job.result()
            except (IOError,KeyError)as e:print('Unavailable',it,repr(e));continue
            print('Verified',it,r['bytes'],flush=True);results.append(r)
    (base/'materials.json').write_text(json.dumps(dict(source='https://polyhaven.com/',license='https://polyhaven.com/license',files=results),indent=1))
    print('Total verified',len(results),'of',len(inputs))
if __name__=='__main__':main()
