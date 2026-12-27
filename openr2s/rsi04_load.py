"""An inertial load with one or more compliant support frames. No sensors, image data or actor taxonomy."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

@dataclass(frozen=True)
class Support:
    # Centre of the equivalent support frame, its unsigned load axis and the active intervals.
    xyz:np.ndarray
    axis:np.ndarray
    on:np.ndarray

@dataclass(frozen=True)
class Load:
    length:float
    mass:float
    radius:float
    gravity:float=9.81

@dataclass(frozen=True)
class Response:
    hz:float=7.
    damping:float=.93
    angular_hz:float=7.

def unit(v):
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    if (norm<1e-8).any() or not np.isfinite(norm).all():raise ValueError('invalid axis')
    return v/norm

@lru_cache(64)
def build(body,dt):
    l,m,r=body.length,body.mass,body.radius
    if not (0<2*r<l<1 and 0<m<5 and 0<=body.gravity<=20):raise ValueError('body scale')
    xml=f"""<mujoco><option timestep="{dt}" gravity="0 0 {-body.gravity}" integrator="Euler"/>
    <worldbody><body><freejoint/>
    <geom type="capsule" fromto="{-l/2+r} 0 0 {l/2-r} 0 0" size="{r}" mass="{m}"/>
    </body></worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)

def schedule(drives,fps):
    if not drives or not 1<=fps<=240:raise ValueError('support or clock')
    n=len(drives[0].on)
    if not 2<=n<=5000:raise ValueError('length')
    sub=max(2,int(np.ceil(300/fps)))
    dt=1/(sub*fps)
    weights=[];centers=[];directions=[]
    for drive in drives:
        if (drive.xyz.shape!=(n,3) or drive.axis.shape!=(n,3) or drive.on.shape!=(n,)
            or not np.isfinite(drive.xyz).all() or not np.isin(drive.on,[0,1]).all()):raise ValueError('support shape')
        weights.append(drive.on.astype(float));centers.append(drive.xyz);directions.append(unit(drive.axis))
    w=np.stack(weights,1)
    norm=w/np.maximum(1,w.sum(1,keepdims=True))
    pos=np.stack(centers,1);axes=np.stack(directions,1)
    # Axis sign is arbitrary. Align with the first active axis, including when supports overlap.
    ref=axes[np.arange(n),np.argmax(w,1)]
    signs=np.where((axes*ref[:,None]).sum(-1,keepdims=True)<0,-1.,1.)
    axis=(norm[:,:,None]*axes*signs).sum(1)
    active=w.sum(1)>0
    axis[~active]=[1,0,0]
    rigid=(norm[:,:,None]*pos).sum(1)
    # Weight forces equally in a handover. Compute velocities of each frame before mixing.
    def blend(a):return (norm[:-1,:,None]*a).sum(1)
    speed=blend(np.diff(pos,axis=0))*fps
    target=rigid[:-1,None,:]+speed[:,None,:]*np.arange(sub)[None,:,None]*dt
    delta=blend(np.diff(axes,axis=0)*signs[:-1])
    a0=unit(axis[:-1])
    a=unit(a0[:,None]+delta[:,None]*np.arange(sub)[None,:,None]/sub)
    omega=np.cross(a0,delta)*fps
    return n,sub,dt,active,rigid,unit(axis),target,speed,a,omega

def run(body,initial,plan,params):
    n,sub,dt,on,rigid,direct,target,speed,a,omega=plan
    if not (0<params.hz<=20 and 0<params.damping<=2 and 0<params.angular_hz<=20):raise ValueError('response')
    x0,axis0=initial
    if np.shape(x0)!=(3,) or np.shape(axis0)!=(3,) or not np.isfinite(x0).all():raise ValueError('initial')
    model=build(body,dt)
    data=mj.MjData(model)
    # World-frame equivalent wrench applied at COM, with independent torsional response.
    e=np.array([1.,0,0]);v=np.empty(3)
    data.qpos[:3]=x0
    data.qpos[3:]=np.roll(Rotation.align_vectors(unit(axis0),e)[0].as_quat(),1)
    pos=np.empty((n,3));axes=np.empty((n,3));pos[0]=x0;axes[0]=unit(axis0)
    ext=data.xfrc_applied[1];mass=body.mass;I=model.body_inertia[1,1]
    freq=2*np.pi*params.hz;af=2*np.pi*params.angular_hz
    k=mass*freq**2;c=mass*2*params.damping*freq
    ka=I*af**2;ca=I*2*params.damping*af
    F0=k*target+c*speed[:,None,:]
    # Until first contact a rest surface balances weight. Release after pickup allows free fall.
    started=False
    for i in range(n-1):
        if not on[i]:
            ext[:]=0
            if not started:ext[2]=mass*body.gravity
            mj.mj_step(model,data,nstep=sub)
        else:
            started=True
            for j in range(sub):
                mj.mju_rotVecQuat(v,e,data.qpos[3:])
                tx,ty,tz=a[i,j]
                sig=ka if v@a[i,j]>=0 else -ka
                x,y,z=v
                # Angular velocity in world coordinates from body-local free-joint velocities.
                w=np.empty(3)
                mj.mju_rotVecQuat(w,data.qvel[3:],data.qpos[3:])
                ext[:3]=F0[i,j]-k*data.qpos[:3]-c*data.qvel[:3]
                ext[3:]=sig*np.array([y*tz-z*ty,z*tx-x*tz,x*ty-y*tx])+ca*(omega[i]-w+(w@v-omega[i]@v)*v)
                mj.mj_step(model,data)
        pos[i+1]=data.qpos[:3]
        mj.mju_rotVecQuat(axes[i+1],e,data.qpos[3:])
    if sum(x.number for x in data.warning) or not np.isfinite(pos).all() or np.max(abs(pos))>50:raise RuntimeError('unstable load')
    return dict(xyz=pos,axis=axes)

def rigid(initial,plan):
    active,centers,axes=plan[3:6]
    # Kinematic comparator. Hold until first support and at release.
    out=[np.array(initial[0]),np.array(initial[1])]
    p=[];a=[]
    for i,t in enumerate(active):
        if t and i:out=centers[i],axes[i]
        p.append(out[0]);a.append(out[1])
    return dict(xyz=np.array(p),axis=np.array(a))
