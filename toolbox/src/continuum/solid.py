"""SI units. V1 scripts/p4/geometry.py rounded shape and six tets per cell."""
import itertools
import numpy as np

SIZE=np.array([.150,.1084,.0692])
SHAPE=(11,9,7)
MASS=.104
def grid(shape=SHAPE):
    return np.stack(np.meshgrid(*(np.linspace(-1,1,n) for n in shape),indexing='ij'),axis=-1).reshape(-1,3)
def determinants(x,t):
    return np.linalg.det(x[...,t[:,1:],:]-x[...,t[:,:1],:])
def mesh(d=SIZE,shape=SHAPE):
    x,y,z=grid(shape).T
    v=np.column_stack([x*(1-.055*y*y-.03*z*z),y*(1-.034*x*x-.096*z*z),z*(1-.07*x*x-.08*y*y)+1])*np.array(d)/2
    stride=np.array([shape[1]*shape[2],shape[2],1])
    base=np.arange(len(v)).reshape(shape)[:-1,:-1,:-1].ravel()
    t=np.concatenate([base[:,None]+np.cumsum((0,)+s) for s in itertools.permutations(stride)]).astype('i')
    neg=determinants(v,t)<0
    t[neg]=t[neg][:,[0,2,1,3]]
    vol=determinants(v,t)/6
    if not np.all(vol>0):raise ValueError('inverted rest element')
    return v.astype('f'),t,vol
def ramp(t,a,b):
    u=np.clip((t-a)/(b-a),0.,1.)
    return u*u*(3-2*u)
def plates(hz):
    t=np.arange(int(2.5*hz)+1)/hz
    w=SIZE[1]
    a=(.006+.035*w)*ramp(t,.28,.65)+.045*w*ramp(t,.9,1.25)-(.006+.08*w)*ramp(t,1.52,1.95)
    gap=w+.012-2*a
    p=np.zeros((len(t),2,3))
    p[:,:,1]=(gap[:,None]/2+.006)*[-1,1]
    p[:,:,2]=SIZE[2]/2
    return p,np.tile(np.eye(3),(len(t),1,1)),np.array([.090,.006,.056])
