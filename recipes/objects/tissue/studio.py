from soft import *
import stage
from functools import lru_cache
import movie,assemble,cv2 as cv
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from stage import surface,part,matrix,draw
@lru_cache(None)
def links(i,new):return np.load(cache/'links3new.npy')
@lru_cache(None)
def feeds():return np.loadtxt(dest/'interfold.csv',delimiter=',',skiprows=1)
@lru_cache(None)
def cloth():return np.load(cache/(take+'.npy'))
@lru_cache(None)
def uv(h,w):return np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h))
def world(j):
 p=cloth()[j];u,v=uv(107,65)
 span=min(186,84+feeds()[j,2])
 # crop the inventory to the visible material, interpolating on the simulated grid
 y=v*span/dy;x=u*(W-1)
 a=np.stack([map_coordinates(g,[y,x],order=3,mode='nearest') for g in p.transpose(2,0,1)],axis=-1)
 return a
def front(j):
 p=world(j)
 v,f=surface(p)
 a,b=uv(*p.shape[:2])
 v[:,6:8]=np.c_[a.ravel()*128,b.ravel()*min(186,84+feeds()[j,2])]
 return part(v,f,'FFFEF8',10)
def following(j):
 p=stage.sheet(max(.05,feeds()[j,4]),[0,0],True)
 v,f,c,t,m=p
 v=v.reshape(108,121,8)[::2,::2,:].copy()
 q=v[:,:,:3]
 # preserve overlap transport and provide a few mm of separation along the lip
 q[:,:,1]=np.maximum(q[:,:,1],3.1+.24*(q[:,:,2]-56))
 q[:,:,2]=56+(q[:,:,2]-56)*107/106
 return part(*surface(q),'FAF9F1',3)
@lru_cache(None)
def pack():return stage.obj(3,True,0,plan(3,True,0)[0])[:-1]
def obj(i,new,j,d):return pack()+[front(j),following(j)]
def scene(i,ch,j):
 d,a=plan(i,True,j)
 g=obj(3,True,j,d)
 for pose,(b,*_) in zip(links(i,True)[j],a):
  g+=stage.stand(*b[0])
  g.extend(part(*geom,c,0,pose[k]) for k,geom,c in stage.armdata())
 return d,a,g
def close(j,d):
 x,y,z=d['pin']
 if j<302:
  return (30,12,[x*.46,y*.46,max(104,101+.48*(z-126)) if j>110 else 104],200+max(0,z-126)*.71 if j>110 else 200)
 return (43,9,[x,y,z-74],267)
def samples():
 mats=[]
 for j in [100,149,192,235,285,346,354,365,449]:
  d,a,g=scene(3,4,j)
  k=close(j,d)
  if j in [285,449]:k=(-26,11,np.array(d['pin'])-[0.,0.,73.],250)
  im=draw(g,k,420,400,3,1.18)
  cv.putText(im,str(j),(16,26),cv.FONT_HERSHEY_SIMPLEX,.6,(0,40,60),2,cv.LINE_AA)
  mats.append(im)
 cv.imwrite(str(cache/(take+'.jpg')),np.vstack([np.hstack(mats[k:k+3]) for k in (0,3,6)])[:,:,::-1],[1,94])
import ctypes as ct
def ink():
 dll=ct.CDLL(str(Path(__import__('os').environ.get('OPENR2S_BUILD','build'))/('paper_draw.dll' if sys.platform=='win32' else 'paper_draw.so')))
 dll.image.argtypes=stage.lib.image.argtypes
 dll.image.restype=None
 stage.lib=dll
ink()
take='main'
if __name__=='__main__':
 for name in sys.argv[1:]:
  take=name;cloth.cache_clear();samples()
