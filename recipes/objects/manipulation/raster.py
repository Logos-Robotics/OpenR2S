"""Shared V6 CPU rasterizer. No robot or capture files required."""
from functools import lru_cache
from pathlib import Path
from math import cos, sin
import ctypes as C
import numpy as np
import cv2 as cv
class Mesh(C.Structure):
 _fields_=[('v',C.c_void_p),('f',C.c_void_p),('n',C.c_int),('m',C.c_int),('kind',C.c_int),('rgb',C.c_float*3),('T',C.c_float*12)]
import os
lib=C.CDLL(str(Path(os.environ.get('OPENR2S_BUILD','build'))/('draw.dll' if os.name=='nt' else 'draw.so')))
lib.image.argtypes=[C.POINTER(Mesh),C.c_int,C.c_int,C.c_int,C.c_float,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
lib.image.restype=None
def camera(yaw,elev,target):
 a,b=np.deg2rad([yaw,elev])
 c=np.array([[cos(a),sin(a),0],[-sin(a)*sin(b),cos(a)*sin(b),cos(b)],[sin(a)*cos(b),-cos(a)*cos(b),sin(b)]])
 return np.ascontiguousarray(np.c_[c,-c@np.array(target)],'f')
@lru_cache(16)
def background(w,h):
 y,x=np.mgrid[0:h,0:w].astype('f')
 v=206+16*y/h-26*((x/w-.53)**2+(y/h-.57)**2)
 return np.stack([v-5,v+1,v+4,x*0],axis=-1).astype('uint8')
def draw(groups,key,w,h,i,aa,atlas):
 W,H=[int(round(t*aa/4))*4 for t in [w,h]]
 img=background(W,H).copy();cam=camera(*key[:3]);px=W/key[3]
 shadow=np.zeros((H//4,W//4),'uint8')
 mesh=(Mesh*len(groups))()
 for k,(v,f,c,t,m) in enumerate(groups):
  mesh[k]=Mesh(v.ctypes.data,f.ctypes.data,len(v),len(f),t,(C.c_float*3)(*c),(C.c_float*12)(*m[:3].ravel()))
 lib.image(mesh,len(mesh),W,H,px,cam.ctypes.data,img.ctypes.data,atlas.ctypes.data,shadow.ctypes.data,i==2)
 size=max(1,min(int(px*2),15))
 shadow=cv.dilate(shadow,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*size+1,2*size+1)))
 s=cv.GaussianBlur(shadow,(0,0),min(19,max(1.,px*4.8)))
 sh=cv.resize(s,(W,H));sh[img[:,:,3]>0]=0
 shade=cv.cvtColor(cv.convertScaleAbs(sh,alpha=.16),cv.COLOR_GRAY2RGB)
 rgb=cv.subtract(img[:,:,:3],shade)
 return cv.resize(rgb,(w,h),interpolation=cv.INTER_AREA) if W!=w or H!=h else rgb
