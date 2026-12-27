"""Local-only audit for RX-7. Run from project V6 or unpacked delivery."""
import os,sys,csv,json,hashlib,subprocess,re
from pathlib import Path
import cv2 as cv,numpy as np
ME=Path(__file__).resolve().parent
ROOT=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
D=ME.parent if ME.name=='simulation' else ROOT/'delivery/objects/OBJ01/v04'
R=Path(os.environ.get('RX7_RUN',str(ROOT/'records/objects/OBJ01/r04' if ME.name!='simulation' else D/'recheck')))
D=Path(os.environ.get('OPENR2S_CAR_DIR', D))
SRC=Path(os.environ.get('RX7_VIDEOS',os.environ.get('V6_VIDEOS',str(Path('data')/'videos'))))
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def video(i):
    m=read(D/'manifest.json')[i-1]
    p=SRC/m['file'];assert sha(p)==m['sha256']
    return cv.VideoCapture(str(p))
def frame(i,n):
    c=video(i);c.set(1,n);ok,f=c.read();c.release();assert ok;return f
def ff():

    import imageio_ffmpeg as ff
    return ff.get_ffmpeg_exe()
if __name__=='__main__':
    R.mkdir(exist_ok=True,parents=True)
    if (D/'manifest.json').exists():
        files=[(SRC/m['file'],m['sha256']) for m in read(D/'manifest.json')]
    else:
        rows=list(csv.reader((D.parents[1]/'clips.csv').open(encoding='utf-8-sig')))
        files=[(SRC/r[3],r[-1]) for r in rows if r[0]=='OBJ01']
    assert len(files)==6
    split=dict(model=[1,3,5],fit=[2],development=[4],holdout=[],duplicate={'6':4},
       scope='One free run only. Fit only, no rolling holdout. Clip 4 reserved for static exterior projection and roof press review. Geometry evaluation uses no target trajectory.')
    m=[];pts=[]
    for i,(p,h) in enumerate(files,1):
        assert sha(p)==h
        c=cv.VideoCapture(str(p));v=[];same=[];last=None
        info=subprocess.run([ff(),'-hide_banner','-i',str(p)],stderr=subprocess.PIPE).stderr.decode('utf8','replace')
        stream=[s.strip() for s in info.splitlines() if 'Stream #' in s or 'Duration:' in s or 'rotation' in s]
        while True:
            ret,f=c.read()
            if not ret:break
            n=len(v);v.append(c.get(0)/1000);pts.append([i,n,'%.8f'%v[-1]])
            if last is not None and np.array_equal(last,f):same.append(n)
            last=f
        dt=np.diff(v)
        item=dict(clip=i,file=p.name,sha256=h,frames=len(v),w=int(c.get(3)),h=int(c.get(4)),fps=c.get(5),rotation_meta_deg=c.get(48),start_s=v[0],last_pts_s=v[-1],dt_min_med_max_s=np.percentile(dt,[0,50,100]),identical_to_previous=same,stream=stream)
        print(i,len(v),item['dt_min_med_max_s'],len(same),stream[:1]);m.append(item);c.release()
    assert m[3]['sha256']==m[5]['sha256'] and len(set(x['sha256'] for x in m))==5
    dump(D/'manifest.json',m);dump(D/'split.json',split)
    with (D/'evaluation/pts.csv').open('w',newline='') as f:csv.writer(f).writerows([['clip','frame','time_s']]+pts)
    print(sha(D/'manifest.json'),sha(D/'split.json'))
    for i,ns in [(1,[1,64,121,275]),(3,[3,95,183]),(5,[0,105,166]),(2,[0,82,100,116,130,139])]:
        for n in ns:cv.imwrite(str(R/f'{i}_{n}.jpg'),frame(i,n),[1,97])
