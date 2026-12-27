"""PiPER single tissue case. All assets and base trajectories from frozen B."""
from pathlib import Path
import sys,ctypes as ct,numpy as np,time,shutil
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'manipulation'))
import common
from common import read,dump,sha,tab
from scipy.spatial.transform import Rotation
from pour import ease
def step(t,a,b):return float(ease((t-a)/(b-a)))
base=common.D/'OBJ03'
cache=common.R.parent/src.name
dest=common.D.parent/src.name
def out(i):
 assert i==3
 return dest
def plan0(i,new,j):
 from paths import plan
 return plan(i,new,j)
def plan(i,new,j):
 d,arms=plan0(i,new,j)
 if new and i==3:
  # Same endpoints and extraction time. Two smooth lateral strokes with a short wrist reversal.
  t=j/30
  x=-121*step(t,9.55,11.08)
  y=-58*step(t,9.55,10.82)+55*(step(t,11.35,11.98)-step(t,12.02,12.71))
  d.update(shift=[x,y],pin=[-7+x,1+y,d['pin'][2]])
  b,p,r,s=arms[0];arms=[(b,np.array(d['pin']),r,s)]
 return d,arms
def arms():
 import paths,stage
 global plan0
 plan0=paths.plan
 paths.R=cache;paths.out=out;paths.plan=plan
 paths.bake(3,True)
 assert read(dest/'new_ik.json')['arms'][0]['valid']
 rows=[]
 for j in range(450):
  d,[(b,p,r,gap)]=plan(3,True,j)
  rows.append([j/30,*p,2*gap,*Rotation.from_matrix(r).as_quat(),0,d['feed'],*d['shift'],*d['pin']])
 tab(dest/'new_targets.csv',(base/'new_targets.csv').read_text(encoding='utf-8-sig').splitlines()[0].split(','),rows)
 for f in ['interfold.json','interfold.csv','same_ik.json','same_targets.csv','same_ik.csv','same_clearance.json']:
  shutil.copyfile(base/f,dest/f)
 import verify
 verify.out=out;verify.links=lambda i,n:np.load(cache/'links3new.npy')
 verify.run(3,True)
W,H=33,54
dx,dy=128/(W-1),186/(H-1)
def seed():
 # Integrate a unit tangent to build corrugation without inserting extra material.
 d=np.arange(H)[:,None]*dy
 u=(np.arange(W-1)+.5-W//2)*dx
 latch=np.clip((d-18)/58,0,1);latch=latch**2*(3-2*latch)
 ang=(.46*np.sin(u*np.pi*.125+.21)+.07*np.cos(u*.31-1.9))*(1-latch)*np.clip((abs(u)-12)/10,0,1)
 ang+=latch*.545*np.sin(u*np.pi*.125)
 def integrate(y):
  v=np.c_[np.zeros(H),np.cumsum(y*dx,axis=1)]
  return v-v[:,[W//2]]
 x=-7+5.2*latch+integrate(np.cos(ang))
 y=1-4.0*latch+integrate(np.sin(ang))
 return np.ascontiguousarray(np.stack([x,y,140-d+0*x],axis=-1))
def drive():
 a=np.loadtxt(dest/'new_targets.csv',delimiter=',',skiprows=1)
 b=np.loadtxt(dest/'interfold.csv',delimiter=',',skiprows=1)
 assert np.allclose(a[:,10],b[:,2])
 return np.c_[a[:,1:4],a[:,10],b[:,4],[step(t,3.64,4.05) for t in a[:,0]]]
def curvature(pleats):
 # Signed reference curvature, defined in material coordinates. No animated wave input.
 x,y=np.meshgrid((np.arange(W)-W//2)*dx,np.arange(H)*dy)
 ang=.48*np.sin(.208*x+.008*y-1.1)+.29*np.sin(.39*x-.016*y+.9)+.11*np.sin(.68*x+.031*y)
 ang*=.56+.44*np.tanh((abs(x)+.8*y-19)/8)
 kx=np.gradient(ang,axis=1)*dx
 ky=dy*(.36*np.exp(-((y-91-.04*x)/4)**2)-.155*np.exp(-((y-99+.03*x)/7)**2)+.045*np.sin(.21*y-.043*x))
 return np.stack([kx,ky],axis=2).copy(order='C')*pleats
def solve(sub=10,iterations=9,gravity=9810.,k=2400.,drag=1.9,air=4.,n=450,pleats=1.05,trajectory=None):
 tic=time.time();d=(drive() if trajectory is None else np.asarray(trajectory,dtype=float))[:n];rest=seed()
 if d.shape!=(n,6) or n<2 or not np.isfinite(d).all() or sub<1 or iterations<1:
  raise ValueError("Invalid input grid or timestep")
 u=np.arange((len(d)-1)*sub+1)/sub
 act=np.stack([np.interp(u,np.arange(len(d)),v) for v in d.T],axis=1).copy(order='C')
 q=np.zeros((len(d),H,W,3))
 fun=ct.CDLL(str(Path(__import__('os').environ.get('OPENR2S_BUILD','build'))/('sheet.dll' if sys.platform=='win32' else 'sheet.so'))).evolve
 fun.argtypes=[ct.c_int]*5+[ct.c_double]*10+[ct.c_void_p]*4
 curv=curvature(pleats)
 status=fun(W,H,n,sub,iterations,dx,dy,56.,14.,12.,4.9,gravity,drag,air,k,rest.ctypes.data,act.ctypes.data,q.ctypes.data,curv.ctypes.data)
 if not status or not np.isfinite(q).all():raise ValueError("Thin sheet integration failed")
 print('runtime',round(time.time()-tic,2),'s',flush=True)
 return q
def metrics(q):
 d=drive()[:len(q)]
 corners=q[:,0,[0,-1],2];sag=q[:,0,16,2,None]-corners
 lag=np.mean(q[:,-1,:,:2],axis=1)-q[:,0,16,:2]
 e1=np.linalg.norm(np.diff(q,axis=2),axis=-1)/dx-1
 e2=np.linalg.norm(np.diff(q,axis=1),axis=-1)/dy-1
 return np.c_[d[:,3:5],sag,lag,100*np.maximum(abs(e1).max((1,2)),abs(e2).max((1,2))),np.ptp(q[:,:,:,1],axis=(1,2)),q[:,:,:,2].min((1,2))]
def run(name,**kw):
 q=solve(**kw)
 np.save(cache/(name+'.npy'),q);r=metrics(q)
 print('mm: pull second sagL sagR lagX lagY maxAbsStrain% depth minZ')
 for j in [90,123,150,180,202,206,210,231,280,311,335,355,362,378,388,413,449]:
  if j<len(q):print(j,r[j].round(2))
 print('peak',np.max(abs(r),axis=0).round(3))
if __name__=='__main__':
 if sys.argv[1]=='arms':arms()
 else:run(sys.argv[1],**dict(zip(['k','gravity','drag','air','sub','iterations','n'],[float(x) if j<4 else int(x) for j,x in enumerate(sys.argv[2:])])))
