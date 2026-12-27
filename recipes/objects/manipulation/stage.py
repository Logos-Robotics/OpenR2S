from paths import *
import cv2 as cv, ctypes as C
from functools import lru_cache
cv.setNumThreads(1)
class Mesh(C.Structure):
 _fields_=[('v',C.c_void_p),('f',C.c_void_p),('n',C.c_int),('m',C.c_int),('kind',C.c_int),('rgb',C.c_float*3),('T',C.c_float*12)]
import os
lib=C.CDLL(str(Path(os.environ.get('OPENR2S_BUILD','build'))/('draw.dll' if os.name=='nt' else 'draw.so')))
lib.image.argtypes=[C.POINTER(Mesh),C.c_int,C.c_int,C.c_int,C.c_float,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
lib.image.restype=None
@lru_cache(None)
def texture():
 return np.ascontiguousarray(np.vstack([cv.resize(cv.imread(str(old(i)/'assets'/s)),(1536,864),interpolation=cv.INTER_AREA)[:,:,::-1] for i,s in [(3,'wrap.png'),(3,'top.png'),(2,'sleeve.png')]]))
def rgb(c):return tuple(bytes.fromhex(c)) if isinstance(c,str) else c
I=matrix()
def part(v,f,color,kind=0,M=I):
 return (np.ascontiguousarray(v,'f'),np.ascontiguousarray(f,'i'),rgb(color),kind,M)
def combine(lst):
 vs=[];fs=[];n=0
 for v,f in lst:vs.append(v);fs.append(f+n);n+=len(v)
 return np.vstack(vs),np.vstack(fs)
@lru_cache(None)
def armdata():
 a=np.load(R/'links.npz');groups={}
 for k in a.files:
  if k.endswith('v'):
   g=k[:-1];link=int(g.split('_')[0])
   groups.setdefault((link,tuple(a[g+'c'])),[]).append((a[k],a[g+'f']))
 return [(i,combine(l),c) for (i,c),l in groups.items()]
@lru_cache(None)
def links(i,new):return np.load(R/('links%d%s.npy'%(i,'new' if new else 'same')))
@lru_cache(None)
def assets(i):
 meta=read(R/f'asset{i}.json');a=np.load(R/f'asset{i}.npz');groups={}
 for j,obj in enumerate(meta):
  k=str(j);o=obj['obj'];p=obj['parent'];m=obj['material'];c=tuple(obj['color']);kind=0
  group='static'
  if i==1:
   if p.startswith('Wheel'):group=p
   if m in ('Sunburst','Lens','Glass','Chrome','Silver','Satin','Gunmetal','Lip'):kind=1
  if i==2:
   if p=='Closure':group='cap'
   if m=='PET':kind=8
   if m=='Sleeve':kind=6;group='label'
   if o=='External RH':kind=1;group='outer';c=(221,138,51)
   if o=='Internal RH':group='inner';c=(24,124,107);kind=1
   if o=='Cap':group='capwall'
  if i==3:
   kind={'Printed film':4,'Top film':5,'Pulp':3,'Wrapped folds':3}.get(m,0)
   if o.startswith('Loose'):group='leaf'
  if i==4:
   kind=2 if 'velour' in m or m in ['Felt','Piping'] else 0
  shapes={float(q):a[h] for q,h in obj['shapes'].items()}
  v=a[k+'v'];f=a[k+'f']
  groups.setdefault((group,c,kind,tuple(sorted(shapes))),[]).append((v,f,shapes))
 res=[]
 for (group,c,kind,knots),stuff in groups.items():
  v,f=combine([(v,f) for v,f,s in stuff]);shapes={key:np.vstack([s[key] for v,f,s in stuff]) for key in knots}
  shapes[0.]=v[:,:3]
  res.append((group,c,kind,v,f,shapes,sorted(shapes)))
 return res
def normals(v,f):
 p=v[:,:3];a,b,c=p[f].transpose(1,0,2);n=np.cross(b-a,c-a)
 v[:,3:6]=np.stack([np.bincount(f.ravel(),np.repeat(q,3),minlength=len(p)) for q in n.T],1)
 v[:,3:6]/=np.maximum(np.linalg.norm(v[:,3:6],axis=1,keepdims=True),1e-8)
 return v
@lru_cache(8)
def boxgeom():
 v=[];f=[]
 for i in range(3):
  for s in [-1,1]:
   a=np.roll([[s,-1,-1],[s,1,-1],[s,1,1],[s,-1,1]],i,axis=1)
   f.extend(np.array([[0,1,2],[0,2,3]])+len(v))
   v.extend(np.c_[a*.5,np.tile(np.eye(3)[i]*s,(4,1)),np.zeros((4,2))])
 return np.array(v,'f'),np.array(f,'i')
def box(loc,size,col,rot=np.eye(3),kind=3):
 v,f=boxgeom();v=v.copy();v[:,:3]*=size
 return part(v,f,col,kind,matrix(loc,rot))
def revolve(profile,n=96):
 a=np.linspace(0,2*pi,n+1)[None,:];r,z=np.array(profile).T
 x=np.stack([r[:,None]*np.cos(a),r[:,None]*np.sin(a),z[:,None]+0*a],axis=-1)
 return surface(x)
def surface(x):
 h,w=x.shape[:2];k=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
 f=np.stack([k,k+1,k+w+1,k,k+w+1,k+w],1).reshape(-1,3).astype('i')
 return normals(np.c_[x.reshape(-1,3),np.zeros((w*h,5))].astype('f'),f),f
@lru_cache(12)
def stand(x,y,z):
 ret=[]
 if z>0:
  for r,a,b,c in [(86,0,11,'343E48'),(66,11,z-14,'B7BEC2'),(70,z-45,z-38,'C04F34'),(78,z-14,z,'425061')]:
   ret.append(part(*revolve([(0,a),(r,a),(r,b-1),(r-1,b),(0,b)]),c,0,matrix([x,y,0])))
 else:ret.append(part(*revolve([(0,-1),(82,-1),(82,0),(0,0)]),'475561',0,matrix([x,y,0])))
 return ret
@lru_cache(None)
def glass():
 return revolve([(0,0),(37,0),(40,2),(41,9),(51,119),(51,122),(49.5,123.5),(48,123),(48,119),(38,9),(37,6),(0,6)],144)
@lru_cache(1)
def feeds():return np.loadtxt(out(3)/'interfold.csv',delimiter=',',skiprows=1)
def sheet(length,shift,second=False):
 # Material strip bends to follow the pinch point and relaxes after the trailing edge clears the slit.
 u,h=np.meshgrid(np.linspace(-1,1,121),np.linspace(0,min(186,length),108))
 above=max(0,length-186);z=h+56+above
 a=np.minimum(h/84,1);b=h/max(1,min(186,length))
 edge=np.exp(-((abs(u)-.92)/.058)**2)*.21*np.sin(3.8*h)*np.cos(126*u)
 x=u*(54+10*a)-7*b
 wave=3.6*np.sin(6*u+.046*h)+1.9*np.sin(13*u-.06*h)+np.sin(22*u-.08*h)+edge
 wave-=4.5*np.exp(-((h-39+4*u)*.45)**2)
 pinch=np.exp(-((h-min(186,length)+14)/23)**2-(u/.29)**2)
 y=(3 if second else -2)+wave*np.tanh(h*.042)*(1-pinch)+3*pinch
 z+=(1.94*np.cos(3*u)+.85*np.cos(u*7))*a*(1-pinch)
 if second:
  y+=.339*h;z-=h*.06
 else:
  y-=.12*np.minimum(h,80)*(1-b)
  x+=shift[0]*(.83+.17*b)
  y+=shift[1]*(.83+.17*b)
 return part(*surface(np.stack([x,y,z],-1)),'F1ECE2' if not second else 'FCF9F1',3)
def obj(i,new,j,d,cut=False):
 result=[];q=d.get('q',0.)
 for g,c,kind,v,f,sh,keys in assets(i):
  M=I
  if i==1:
   M=matrix(d['pos'],d['ori'])
   if g.startswith('Wheel'):
    center=np.array([41.35 if g[6]=='F' else -38.05,0,10.65]);turn=ry(np.rad2deg(d['wheel']))
    M=M@matrix(center-turn@center,turn)
  elif i==2:
   rot=ry(d['angle']);M=matrix(d['pos']-rot[:,2]*116.5,rot)
   if new and g in ['cap','capwall','inner']:
    M=matrix(d['cap']-[0,0,215],rz(d['theta']))
   if cut and g in ['cap','capwall']:
    # Half-section in laboratory coordinates. Keep the inner thread.
    world=v[:,:3]@M[:3,:3].T+M[:3,3]
    f=f[(world[f[:,0],1]>.3)|(world[f[:,0],2]>d['cap'][2]+7.1)]
   if g=='label':
    # Turn sleeve to face the laboratory camera, leaving the jet visible.
    M=M@matrix(r=rz(-24))
  elif i in (3,4):
   if i==3 and new and g=='leaf':continue
   if len(keys)>1 and abs(q)>1e-6:
    k=min(len(keys)-1,max(1,np.searchsorted(keys,q)))
    lo,hi=keys[k-1:k+1];a=(q-lo)/(hi-lo)
    v=v.copy();v[:,:3]=sh[lo]*(1-a)+sh[hi]*a;normals(v,f)
   if i==4:
    M=matrix(d['pos'],np.eye(3) if new else rx(180))
    if new and d['sag']>0:
     v=v.copy();x,y,z=v[:,:3].T
     drop=24*(1-np.exp(-((x+82)**2+(y+128)**2)/6500))*(1-np.exp(-((x-159)**2+y*y)/4600))
     z-=d['sag']*drop
  result.append(part(v,f,c,kind,M))
 if i==2:
  if new:result.append(part(*glass(),'DDDDDD',8,matrix([242,0,0])))
  w=water(new,d['flow']);result.append(part(*w,'FFFFFF',9,I if new else matrix(d['pos'],ry(d['angle']))))
  if new:
   pos=d['cap'];a=rz(d['theta'])
   result.append(box(pos+a@np.array([0,-16.76,0]),[2.9,.53,10],'C23F29',a))
 if i==3 and new:
  result.append(sheet(84+d['feed'],d['shift']))
  if feeds()[j,4]>.12:result.append(sheet(feeds()[j,4],[0,0],True))
 return result
@lru_cache(16)
def water(new,j):
 with np.load(R/('jet' if new else 'sealed')/f'{j}.npz') as n:return n['v'],n['f']

@lru_cache(None)
def props(i,new):
 a=[]
 if i==1 and new:
  T=ry(np.degrees(np.arctan2(48,414)))
  a=[box([-115,0,24],[230,178,48],'576D77'),box([207,0,24]-T[:,2]*6,[np.hypot(414,48),178,12],'A9B4BA',T),
     box([534,0,-3.9],[240,180,8],'556C73'),box([655,0,26],[30,180,52],'CC6843')]
  for s in [-1,1]:
   a+=[box([207,s*82,24]+T[:,2]*.1,[np.hypot(414,48),5,.2],'F8BD47',T),
      box([-115,s*82,48],[230,5,.2],'F8BD47')]
  for k in range(5):
   a.append(box([24+81*k,0,22-9.4*k],[10,154,max(2,39-9.4*k)],'53606C'))
  for k in range(6):a.append(box([437+k*34,70,.3],[2,18,.4],'E4E5DF'))
 if i==4 and new:
  a=[box([0,0,7.5],[582,360,15],'D1BB98'),box([0,440,7.5],[626,406,15],'8BB7A5')]
  for s in [-1,1]:
   a+=[box([s*308,440,52],[10,406,104],'317867'),box([0,440+s*198,52],[618,10,104],'428C79')]
   a+=[box([s*308,440,104],[14,413,7],'256458'),box([0,440+s*198,104],[629,14,7],'2E7163')]
  for x in range(-280,281,28):a.append(box([x,236,53],[6,4,84],'6BA593'))
 return a
def stage(i,ch,j):
 new=ch==4;d,arms=plan(i,new,j)
 G=obj(i,new,j,d)+props(i,new)
 if ch>=3:
  T=links(i,new)[j]
  for pose,(base,point,rot,gap) in zip(T,arms):
   G+=stand(*base[0]);G.extend(part(*g,c,0,pose[k]) for k,g,c in armdata())
  if i==1 and new:
   pt=arms[0][1] if d['pad'] else np.array([-222,0,65])
   G+=[box(pt+[17,0,-4],[8,42,14],'CF7554'),box(pt+[5,0,-9],[23,18,11],'384A54')]
 return d,arms,G
def camera(yaw,elev,target):
 a,b=np.deg2rad([yaw,elev])
 c=np.array([[cos(a),sin(a),0],[-sin(a)*sin(b),cos(a)*sin(b),cos(b)],[sin(a)*cos(b),-cos(a)*cos(b),sin(b)]])
 return np.ascontiguousarray(np.c_[c,-c@np.array(target)],'f')
def view(i,ch,j,d,wide):
 new=ch==4;t=j/30
 if wide and ch>=3:
  if i==1:return (24,20,[120,82,236],1210) if new else (24,21,[53,144,215],902)
  if i==2:return (-37,16,[70,133,317],1020) if new else (-41,18,[6,202,272],907)
  if i==3:return (36,19,[-34,128,344],1000) if new else (38,22,[0,126,249],827)
  if i==4:return (12,24,[35,216,310],1380) if new else (25,24,[0,147,325],1090)
 if i==1:
  if not new:return (29,18,[58,0,18],430) if wide else (34,15,d['pos']+[0,0,21] if isinstance(d['pos'],np.ndarray) else np.array(d['pos'])+[0,0,21],222)
  if t<9.4:return (29,18,np.array(d['pos'])+[0,0,49],320)
  return (6,14,[203,0,55],985) if t<12.1 else (26,17,[526,0,35],359)
 if i==2:
  if not new:return (-23,9,[0,0,200],357 if wide else 333)
  if t<1.38:return (-24,11,[0,0,139],350)
  if t<11.68:return (-8,4,[0,0,224],92 if t>3.68 else 140)
  if t<13.61:return (-21,17,[141,81,226],491)
  if 16.13<t<18.34:return (6,11,[222,0,122],304)
  return (-8,14,[133,0,147],454)
 if i==3:
  if not new:return (41,27,[0,0,75],258 if wide else 261)
  if 5.30<t<10.02:return (74,18,[0,0,136],344)
  return (26,16,[-38 if t>=10.02 else 0,0,151 if t>=10.02 else 98],457 if t>=10.02 else 299)
 if not new:return (-8,31,[0,0,170],671)
 if 6<t<11:return (-33,21,[0,246,196],962)
 return (23,22,[0,d['pos'][1],d['pos'][2]+88],720)
@lru_cache(16)
def background(w,h):
 y,x=np.mgrid[0:h,0:w].astype('f')
 v=206+16*y/h-26*((x/w-.53)**2+(y/h-.57)**2)
 return np.stack([v-5,v+1,v+4,x*0],axis=-1).astype('uint8')
def draw(groups,key,w,h,i=0,aa=1.0):
 W,H=[int(round(t*aa/4))*4 for t in [w,h]]
 img=background(W,H).copy();cam=camera(*key[:3]);px=W/key[3]
 shadow=np.zeros((H//4,W//4),'uint8')
 mesh=(Mesh*len(groups))()
 for k,(v,f,c,t,m) in enumerate(groups):
  mesh[k]=Mesh(v.ctypes.data,f.ctypes.data,len(v),len(f),t,(C.c_float*3)(*c),(C.c_float*12)(*m[:3].ravel()))
 lib.image(mesh,len(mesh),W,H,px,cam.ctypes.data,img.ctypes.data,texture().ctypes.data,shadow.ctypes.data,i==2)
 size=max(1,min(int(px*2),15))
 shadow=cv.dilate(shadow,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*size+1,2*size+1)))
 s=cv.GaussianBlur(shadow,(0,0),min(19,max(1.,px*4.8)))
 sh=cv.resize(s,(W,H));sh[img[:,:,3]>0]=0
 shade=cv.cvtColor(cv.convertScaleAbs(sh,alpha=.16),cv.COLOR_GRAY2RGB)
 rgb=cv.subtract(img[:,:,:3],shade)
 return cv.resize(rgb,(w,h),interpolation=cv.INTER_AREA) if W!=w or H!=h else rgb
def still(i,ch,j,w=664,h=548,aa=1.):
 d,arms,g=stage(i,ch,j)
 frames=[]
 for wide in [True,False]:
  cut=i==2 and ch==4 and 114<=j<332 and not wide
  geo=[*obj(i,True,j,d,True),*g[len(obj(i,True,j,d)):]] if cut else g
  frames.append(draw(geo,view(i,ch,j,d,wide),w,h,i,aa))
 return np.hstack(frames)
if __name__=='__main__':
 import time
 for i,ch,j in [(1,4,67),(1,4,310),(2,4,160),(2,4,509),(3,4,196),(4,4,250),(4,3,88),(3,3,95),(2,3,44),(1,3,53)]:
  t=time.perf_counter()
  x=still(i,ch,j,544,454)
  print(i,ch,j,round(time.perf_counter()-t,3),flush=True)
  cv.imwrite(str(R/f'frame{i}_{ch}_{j}.jpg'),x[:,:,::-1])
