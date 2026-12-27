"""Galaxea offline adapter. Fit an approximate projection and two local load frames on development examples only."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from .rsi04_load import Support, Load, unit, schedule
SIDES=('right','left')
STATE='observation.state'
CMD='action'
BASE=np.array([[0,-1,0],[-1/np.sqrt(2),0,-1/np.sqrt(2)],[1/np.sqrt(2),0,-1/np.sqrt(2)]])

def controls(d,key):
    t=np.asarray(d['timestamp'])
    if not np.allclose(np.diff(t),1/15,atol=1e-5):raise ValueError('nonuniform timestamp')
    out=[]
    for s in SIDES:
        q=np.asarray(d[f'{key}.{s}_ee_pose'],float)
        g=np.asarray(d[f'{key}.{s}_gripper'],float)
        if (q.shape!=(len(t),7) or g.shape!=t.shape or not np.isfinite(q).all() or
            not np.isfinite(g).all() or np.max(abs(np.linalg.norm(q[:,3:],axis=1)-1))>.03):raise ValueError('pose or aperture')
        closed=g<.6*g.max()
        events=np.flatnonzero(np.diff(closed.astype(int)))+1
        if len(events)!=4 or closed[0] or closed[-1]:raise ValueError('expected two handling intervals')
        out.append((q,g,events.reshape(2,2)))
    return out

def reference_order(measured):
    # Only for training association and scoring event identity. Never used by the production adapter.
    _,g,ev=measured[0]
    return int(np.argmin([np.median(g[b+7:e-4]) for b,e in ev]))

def times(u,k):
    (b,r),(l,e)=[a[2][k] for a in u]
    if not b<l<r<e:raise ValueError('no overlapping support')
    return tuple(map(int,[b,l,r,e]))

def project(x,xyz):
    cam=(xyz-x[:3])@(R.from_rotvec(x[3:6]).as_matrix()@BASE).T
    if np.any(cam[:,2]<.04):raise ValueError('outside camera')
    return x[6]*cam[:,:2]/cam[:,2:]+x[7:9],cam[:,2]

def view(model,state):
    x=np.array(model['geometry'])
    xyz=state['xyz'];off=state['axis']*(model['length']/2)
    uv,z=project(x,xyz)
    p,_=project(x,xyz-off);q,_=project(x,xyz+off)
    return np.c_[uv,np.rad2deg(np.arctan2(*(q-p).T[::-1]))%180,np.linalg.norm(q-p,axis=1),p,q]

def lag(command,state):
    a,b=[np.diff(z[:,:3],axis=0) for z in [command,state]]
    return int(np.argmin([np.mean((a[:len(a)-j]-b[j:])**2) for j in range(13)]))

def fit(data):
    poses=[];obs=[];sides=[];disparities=[];delays=[]
    for i,d in data:
        if i not in range(14):raise ValueError('training split')
        state=controls(d,STATE);cmd=controls(d,CMD)
        delays.append([[lag(a[0],b[0]),int(np.median(b[2]-a[2]))] for a,b in zip(cmd,state)])
        b,l,r,e=times(state,reference_order(state))
        ok=np.isfinite(d['pen_uv_deg'][:,0])
        for j,(start,stop) in enumerate([(b,(l+r)//2),((l+r)//2,e)]):
            idx=np.arange(start,stop);idx=idx[ok[idx]]
            p=d['pen_stereo'][idx]
            poses.extend(state[j][0][idx]);obs.extend(p[:,0,:4])
            disparities.extend(p[:,0,0]-p[:,1,0]);sides.extend([j]*len(idx))
    u=np.array(poses);v=np.array(obs);w=np.array(sides)
    rt=R.from_quat(u[:,3:]).as_matrix()
    prior=np.r_[.1,0,.52,0,0,0,350,320,180,-.1,0,0,-.1,0,0,.12]
    width=np.r_[.1,.1,.1,.1,.1,.1,80,30,25,.05,.04,.04,.05,.04,.04,.02]
    def center(x):
        return u[:,:3]+np.einsum('nij,nj->ni',rt,x[9:15].reshape(2,3)[w])
    def residual(x):
        t=center(x)
        cam=(t-x[:3])@(R.from_rotvec(x[3:6]).as_matrix()@BASE).T
        z=np.maximum(cam[:,2],.05)
        uv=x[6]*cam[:,:2]/z[:,None]+x[7:9]
        return np.r_[(uv-v[:,:2]).ravel(),.5*(x[6]*x[15]/z-disparities),4*(x-prior)/width]
    res=least_squares(residual,prior,loss='soft_l1',f_scale=4)
    if not res.success:raise RuntimeError(res.message)
    x=res.x;axes=[]
    for j in range(2):
        sel=w==j;t=center(x)[sel]
        def angle_error(k):
            ax=rt[sel]@k
            p=project(x,t-ax*.5)[0];q=project(x,t+ax*.5)[0]
            dl=np.linalg.norm(p-q,axis=1)-v[sel,3]
            da=(np.rad2deg(np.arctan2(*(p-q).T[::-1]))-v[sel,2]+90)%180-90
            return np.r_[dl,da]
        res=least_squares(angle_error,[.12,0,0],loss='soft_l1',f_scale=5,bounds=(-.18,.18))
        if not res.success:raise RuntimeError(res.message)
        axes.append(res.x)
    return dict(geometry=x.tolist(),axes=unit(np.array(axes)).tolist(),length=float(np.mean(np.linalg.norm(axes,axis=1))),
                delays=np.rint(np.median(delays,axis=0)).astype(int).tolist(),measurements=delays,fit_ids=[i for i,d in data],
                pixels_median=float(np.median(np.linalg.norm(project(x,center(x))[0]-v[:,:2],axis=1))))

def contact(model,j,q):
    x=np.asarray(model['geometry'])
    rot=R.from_quat(q[:,3:])
    return q[:,:3]+rot.apply(x[9+3*j:12+3*j]),rot.apply(model['axes'][j])

def snapshot(prefix):
    # Pick one early monocular observation, using no frame at or after the first close command.
    idx=np.where(np.isfinite(prefix).all(1))[0]
    if not len(idx):raise ValueError('no initial marker')
    med=np.median(prefix[idx,:2],axis=0)
    i=int(idx[np.argmin(np.linalg.norm(prefix[idx,:2]-med,axis=1))])
    return i,prefix[i,:3].copy()

def task(model,cmd,first):
    j,uv=first
    b=cmd[0][2][:,0]
    if not 0<=j<b[0]:raise ValueError('marker must precede both grasps')
    candidates=contact(model,0,cmd[0][0][b])[0]
    pix=project(np.array(model['geometry']),candidates)[0]
    dist=np.linalg.norm(pix-uv[:2],axis=1)
    k=int(np.argmin(dist))
    return dict(event=k,obs_frame=int(j),uv=uv.tolist(),dist=dist.tolist(),window=times(cmd,k))

def seed(model,uv,xyz,axis):
    # One ray at the depth of the incoming frame. Resolve the unobservable out-of-plane tilt by the support prior.
    x=np.asarray(model['geometry'])
    z=project(x,xyz[None])[1][0]
    mat=R.from_rotvec(x[3:6]).as_matrix()@BASE
    ray=np.r_[(np.array(uv[:2])-x[7:9])/x[6],1.]
    angle=np.deg2rad(uv[2]);normal=np.array([-np.sin(angle),np.cos(angle)])
    plane=unit(np.r_[normal,-normal@ray[:2]]@mat)
    return x[:3]+z*ray@mat,unit(axis-plane*(axis@plane))

def prepare(model,signals,info,mode,short=None):
    # No target stream or target-dependent contacts. Inputs are command OR measured pose records.
    if mode not in ('state','raw','delayed'):raise ValueError('motion source')
    k=info['event'];start,_,_,end=info['window']
    if short is not None:start,end=short
    t=np.arange(start,end+1)
    ds=[]
    for j,(q,_,ev) in enumerate(signals):
        lag_p,lag_g=model['delays'][j] if mode=='delayed' else (0,0)
        b,e=ev[k]+lag_g
        on=(t>=b)&(t<e)
        if short is not None:on=np.full(len(t),j==1,bool)
        xyz,axis=contact(model,j,q[np.maximum(0,t-lag_p)])
        ds.append(Support(xyz,axis,on))
    driver=ds[0 if short is None else 1]
    if not np.any(driver.on):raise ValueError('missing first support')
    ini=int(np.argmax(driver.on))
    z0=seed(model,info['uv'],driver.xyz[ini],driver.axis[ini])
    return Load(model['length'],.016,.005),z0,schedule(ds,15),ds
