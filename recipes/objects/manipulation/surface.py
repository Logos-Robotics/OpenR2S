from common import *
sys.path.append(str(root))
import numpy as np,mcubes
from scipy.ndimage import gaussian_filter
from rsi_fluid.model import Case,localize
from rsi_fluid.surface import surface
from pour import classify,CX,CUP,TOP,H,R as radii,S
records=R
R=radii
def volume(v,f):
 a,b,c=v[f].transpose(1,0,2)
 return (a*np.cross(b,c)).sum()/6
def save(folder,i,v,f):
 n=np.zeros_like(v)
 a,b,c=v[f].transpose(1,0,2);norm=np.cross(b-a,c-a)
 for j in range(3):np.add.at(n,f[:,j],norm)
 n/=np.maximum(1e-10,np.linalg.norm(n,axis=1,keepdims=True))
 np.savez(folder/f'{i}.npz',v=np.c_[1000*v,n,np.zeros((len(v),2))].astype('f'),f=f.astype('i'))
def world_water(p,pose,step=.00255):
    x,z,angle=pose
    # A compact grid moves with the cloud. Keep its phase aligned with the workbench.
    base=np.floor(p.min(0)/step)*step-6*step
    shape=tuple(np.ceil((p.max(0)-base)/step).astype(int)+7)
    u=(p-base)/step
    idx=u.astype(int)
    f=u-idx
    density=np.zeros(shape,dtype='f')
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w=np.prod(1-np.abs(f-[a,b,c]),axis=1)
                np.add.at(density,tuple((idx+[a,b,c]).T),w)
    vol=272.000378e-6
    density=gaussian_filter(density,.00322/step,mode='constant')*(vol/len(p)/step**3)
    X,Y,Z=np.ogrid[tuple(slice(0,n) for n in shape)]
    X=X*step+base[0];Y=Y*step+base[1];Z=Z*step+base[2]
    cx,sx=np.cos(angle),np.sin(angle)
    h=((X-x)*sx+(Z-z)*cx)*1000/S+111.5
    radial=np.hypot((X-x)*cx-(Z-z)*sx,Y)
    wall=np.minimum((np.interp(h,H,R)*S*.001-radial),h*S*.001)
    # Clip only inside the vertical range of the two vessels. Above an open lip
    # the field remains free and follows the particles into the other volume.
    neck=np.maximum(wall,(h-213)*S*.001)
    cup=np.maximum(np.minimum(np.interp(Z,*CUP.T)-np.hypot(X-CX,Y),Z-CUP[0,0]),Z-TOP)
    domain=np.where((X-CX)**2+Y**2<.067**2,cup,neck)
    # In the bottle region below the bottom of a tilted flask, the cup takes priority.
    domain=np.where((h<=213)&(h>=0)&(radial<.042),wall,domain)
    domain=np.where((h>212.9)&(radial<.06),np.maximum(neck,domain),domain)
    domain=np.where((X-CX)**2+Y**2<.067**2,np.where(Z<TOP,cup,domain),domain)
    domain=domain.astype('f')
    # A minute extension outside the liquid is used to close the surface at walls.
    level=np.clip(np.partition(density.ravel(),-int(vol/step**3))[-int(vol/step**3)],.20,.60)
    for _ in range(3):
        phi=gaussian_filter(np.minimum(density-level,(domain-.00014)*115),.38)
        v,t=mcubes.marching_cubes(phi,0.)
        v=v*step+base
        signed=volume(v,t)
        err=abs(signed)-vol
        if abs(err)<.7e-6:break
        level=np.clip(level+err*5200,.17,.67)
    if signed<0:t=t[:,::-1]
    return v,t,abs(signed)*1e6

if __name__=='__main__':
 tr=[]
 for k in range(4):
  pack=np.load(records/f'open{k}.npz')
  P=pack['world'];M=pack['motion']
  assert P.shape==(226,1400,3) and np.isfinite(P).all()
  a,b,l=classify(P,M)
  tr.append([k,*pack['trial'],a[-1].sum(),b[-1].sum(),(~(a|b))[-1].sum()])
  if k!=2:continue
  folder=records/'jet';folder.mkdir(exist_ok=True)
  data=[]
  for j,(p,m) in enumerate(zip(P,M)):
   v,f,ml=world_water(p,m)
   save(folder,j,v,f)
   data.append([j,j/30,a[j].sum(),b[j].sum(),(~(a|b))[j].sum(),b[j].sum()*272.000378/1400,ml])
  tab(out(2)/'balance.csv','frame t bottle cup other cup_ml surface_ml'.split(),data)
  print('volume range',min(t[-1] for t in data),max(t[-1] for t in data),flush=True)
 tab(out(2)/'trials.csv','id reach_m tilt_deg remaining received other'.split(),tr)
 folder=records/'sealed';folder.mkdir(exist_ok=True)
 npz=np.load(old(2)/'simulation/fit/clip6.npz')
 case=Case(here/'case.json')
 for j,p in enumerate(localize(npz['world'],npz['motion'])):
  v,f,vol=surface(case.vessel,p,float(npz['d']));save(folder,j,v,f)
 print(tr)
