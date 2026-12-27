"""Planar dynamic rigid body and a prescribed contact patch. No actor type, scene ID or target stream."""
from dataclasses import dataclass
from functools import lru_cache
import mujoco as mj
import numpy as np

@dataclass(frozen=True)
class Body:
    # each box: x,y offset from centre, width and height, in model length units (SI in MuJoCo)
    boxes:tuple
    mass:float
    inertia_radius:float
    def length(self):
        return max(max(w,h) for _,_,w,h in self.boxes)

@dataclass(frozen=True)
class Drive:
    fps:float
    xy:np.ndarray
    radius:float
    # Optional initial load-bearing contact. Axis angle is measured on the moving patch, not on the object.
    angle:np.ndarray=None
    supported:np.ndarray=None

@dataclass(frozen=True)
class Params:
    drag:float=72.
    turning_radius:float=.072
    friction:float=.26
    stiffness_hz:float=7.
    damping_ratio:float=.93
    gravity:float=0.

def validate(body,z0,drive,params):
    if not (0<drive.fps<=240 and 0<drive.radius<1 and 2<=len(drive.xy)<=5000):
        raise ValueError('clock, radius or track length')
    if np.shape(z0)!=(3,) or drive.xy.shape!=(len(drive.xy),2) or not np.isfinite(z0).all() or not np.isfinite(drive.xy).all():
        raise ValueError('state')
    if drive.supported is not None:
        if drive.angle is None or drive.supported.shape!=(len(drive.xy),) or drive.angle.shape!=drive.supported.shape:
            raise ValueError('support schedule and patch axis')
        if not np.isfinite(drive.angle).all() or not np.isin(drive.supported,[0,1]).all():
            raise ValueError('contact state')
    if not (0<body.mass<10 and 0<body.inertia_radius<1 and 0<params.turning_radius<1 and 0<params.drag<500):
        raise ValueError('physical scale')
    for x,y,w,h in body.boxes:
        if w<=0 or h<=0 or not np.isfinite([x,y,w,h]).all():raise ValueError('geometry')

@lru_cache(80)
def build(body,radius,params,patch,dt):
    # The ground/support reaction removes the vertical degree of freedom. In-plane drag approximates table resistance.
    linear=body.mass*params.drag
    rotational=linear*params.turning_radius**2
    iz=body.mass*body.inertia_radius**2
    geoms=''.join(f'<geom type="box" pos="{x} {y} 0" size="{w/2} {h/2} 0.01"/>' for x,y,w,h in body.boxes)
    xml=f"""<mujoco>
    <option gravity="0 {params.gravity} 0" timestep="{dt}" integrator="implicitfast" cone="elliptic" iterations="20" tolerance="1e-10"/>
    <default><geom friction="{params.friction} 0 0" condim="3" solref="{2.15*dt} 1" solimp=".97 .997 .00025"/></default>
    <worldbody>
      <body name="load">
        <joint type="slide" axis="1 0 0" damping="{linear}"/>
        <joint type="slide" axis="0 1 0" damping="{linear}"/>
        <joint type="hinge" axis="0 0 1" damping="{rotational}"/>
        <inertial pos="0 0 0" mass="{body.mass}" diaginertia="{iz*.6} {iz*.6} {iz}"/>
        {geoms}
      </body>
      <body name="driver">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
        <geom type="cylinder" size="{radius} .012" mass="100" contype="{0 if patch else 1}" conaffinity="{0 if patch else 1}"/>
      </body>
    </worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)

def rotate(x,t):
    c,s=np.cos(t),np.sin(t)
    return np.array([x[0]*c-x[1]*s,x[0]*s+x[1]*c])

def rollout(body,z0,drive,params):
    """Integrate from one initial state, with either unilateral collision or a compliant contact at a local material point."""
    validate(body,z0,drive,params)
    patch=drive.supported is not None
    sub=max(2,int(np.ceil(300/drive.fps)))
    dt=1/(drive.fps*sub)
    model=build(body,float(drive.radius),params,patch,dt)
    d=mj.MjData(model)
    n=len(drive.xy)
    poses=np.empty((n,3));poses[0]=z0
    d.qpos[:3]=z0
    d.qpos[3:]=drive.xy[0]
    ncontact=np.zeros(n,int)
    wrench=np.zeros((n,3))
    engaged=False
    path=drive.xy
    freq=2*np.pi*params.stiffness_hz
    if patch:axis=np.unwrap(drive.angle)
    for j in range(1,n):
        velocity=(path[j]-path[j-1])*drive.fps
        if patch:
            omega=(axis[j]-axis[j-1])*drive.fps
            if drive.supported[j-1] and not engaged:
                # Attach only within the bounding extent. No snap or object pose reset.
                diff=path[j-1]-d.qpos[:2]
                r0=rotate(diff,-d.qpos[2])
                gap=min(np.linalg.norm(np.maximum(0,abs(r0-[x,y])-[w/2,h/2])) for x,y,w,h in body.boxes)
                engaged=gap<=drive.radius
                phase=axis[j-1]-d.qpos[2]
            if not drive.supported[j-1]:engaged=False
        for k in range(sub):
            d.qpos[3:]=path[j-1]+velocity*(k*dt)
            d.qvel[3:]=velocity
            if patch:
                d.qfrc_applied[:]=0
                if engaged:
                    r=rotate(r0,d.qpos[2])
                    # Kelvin-Voigt constraint with effective point mass, plus an angular contact spring.
                    e=d.qpos[3:]-(d.qpos[:2]+r)
                    vr=d.qvel[:2]+d.qvel[2]*np.array([-r[1],r[0]])
                    point_mass=body.mass/(1+(r@r)/body.inertia_radius**2)
                    force=point_mass*(freq**2*e+2*params.damping_ratio*freq*(velocity-vr))
                    angle=axis[j-1]+omega*k*dt-phase-d.qpos[2]
                    torque=body.mass*body.inertia_radius**2*(freq**2*angle+2*params.damping_ratio*freq*(omega-d.qvel[2]))
                    d.qfrc_applied[:3]=[force[0],force[1],torque+r[0]*force[1]-r[1]*force[0]]
                    wrench[j]+=d.qfrc_applied[:3]/sub
                    ncontact[j]+=1
            mj.mj_step(model,d)
            if not patch and d.ncon:
                ncontact[j]+=1
                wrench[j]+=d.qfrc_constraint[:3]/sub
        poses[j]=d.qpos[:3]
    if not np.isfinite(poses).all() or np.max(abs(poses[:,:2]))>10 or sum(x.number for x in d.warning):
        raise RuntimeError('unstable simulation')
    return dict(pose=poses,contact=ncontact/sub,wrench=wrench)
