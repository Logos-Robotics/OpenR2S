"""Shared V6 batch I/O. Source frames always stay on the workstation."""
from pathlib import Path
import csv,sys,os,hashlib,json,subprocess,math
HERE=Path(__file__).resolve().parent
ROOT=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
num=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else int((HERE/'id.txt').read_text())
oid='OBJ%02d'%num
base=ROOT/'delivery/objects'
D=HERE.parent if HERE.name=='simulation' else base/oid/'v01'
R=Path(os.environ.get('V6_RUN',str(D/'recheck' if HERE.name=='simulation' else ROOT/'records/objects'/oid/'r01')))
E=D/'evaluation';S=D/'simulation';A=D/'assets';V=D/'video'
for d in [R,E,A,V,S]:d.mkdir(exist_ok=True,parents=True)
source=Path(os.environ.get('V6_VIDEOS',str(Path('data')/'videos')))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def movie(i):
 import cv2 as cv
 row=read(D/'manifest.json')[i-1];p=source/row['file'];assert sha(p)==row['sha256']
 return cv.VideoCapture(str(p))
def get(i,n):
 c=movie(i);c.set(1,n);ok,f=c.read();c.release();assert ok;return f
def ffmpeg():
 import imageio_ffmpeg as ff
 return ff.get_ffmpeg_exe()
def tab(path,header,rows):
 with path.open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows([header]+list(rows))
if __name__=='__main__':
 import cv2 as cv,numpy as np
 groups={2:([3,5,7,8],[1,2,6,10],[4,9]),3:([1,4,5,7],[3,6],[2,8]),4:([1,2,3,6,9,11],[4,7,10],[5,8])}
 model,fit,dev=groups[num]
 dump(D/'split.json',dict(model=model,fit=fit,development=dev,holdout=[],unit='whole recording',notes='No independent repeated excitation. Report single-event fits, no generalization estimate.'))
 if (D/'manifest.json').exists():rows=[(m['file'],m['sha256'],m['action']) for m in read(D/'manifest.json')]
 else:rows=[(a[3],a[-1],a[5]) for a in list(csv.reader((base/'clips.csv').open(encoding='utf-8-sig'))) if a[0]==oid]
 assert sorted(model+fit+dev)==list(range(1,len(rows)+1))
 m=[];pts=[]
 for i,(name,h,action) in enumerate(rows,1):
  p=source/name;assert sha(p)==h
  c=cv.VideoCapture(str(p));v=[];last=None;same=[]
  while True:
   ok,im=c.read()
   if not ok:break
   n=len(v);v.append(c.get(0)/1000);pts.append([i,n,v[-1]])
   if last is not None and np.array_equal(im,last):same.append(n)
   last=im
  info=subprocess.run([ffmpeg(),'-hide_banner','-i',str(p)],stderr=subprocess.PIPE).stderr.decode('utf8','replace')
  streams=[s.strip() for s in info.splitlines() if 'Stream #' in s or 'Duration:' in s or 'rotation' in s]
  m.append(dict(clip=i,file=name,action=action,sha256=h,frames=len(v),w=int(c.get(3)),h=int(c.get(4)),fps=c.get(5),orientation=c.get(48),start_s=v[0],pts_dt_s=np.percentile(np.diff(v),[0,50,100]),identical_frames=same,stream=streams));c.release()
 dump(D/'manifest.json',m);tab(E/'pts.csv',['clip','frame','pts_s'],pts)
 print(oid,len(m),len(pts),sum(len(a['identical_frames']) for a in m),sha(D/'split.json'))
