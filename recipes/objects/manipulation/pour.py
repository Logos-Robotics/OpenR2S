"""Open PET and receiving tumbler. All coordinates in metres, simulation X right, Z up."""
from pathlib import Path
import numpy as np,json
spec=json.loads(Path(__file__).with_name("case.json").read_text())["vessel"]
H,R=np.array(spec["profile_mm"]).T
S=1.;SIDES=48
def clearance_mm(local):
    x,y,z=np.moveaxis(local*1000,-1,0);z=z+111.5
    return np.minimum(np.minimum(z,H[-1]-z),np.interp(z,H,R)-np.hypot(x,y))
import os,sys,time
BASE=.1165
CX=.242
TOP=.123
CUP=np.array([[.006,.037],[.009,.038],[.119,.048],[.123,.048]])
HZ=1200
def ease(x):
    x=np.clip(x,0.,1.)
    return x**3*(10+x*(-15+6*x))
def motion(t,reach,angle):
    def s(a,b):return ease((t-a)/(b-a))
    lift=s(0.,1.24)-s(5.62,6.93)
    x=reach*(s(.42,1.92)-s(5.,6.55))
    z=BASE+(.218-BASE)*lift
    a=np.radians(87)*(s(1.04,2.5)-s(4.88,6.13))+np.radians(angle-87)*(s(2.25,3.68)-s(4.37,5.19))
    return np.stack([x,z,a],axis=-1)
def shell(name,spec,bottom,extra):
    # Open rim, solid bottom and thick external backing for the coupling kernel.
    profile=[(bottom,0),(bottom,spec[0][1]+extra)]+[(z,r+extra) for z,r in spec]+list(spec[::-1])+[(spec[0][0],0)]
    nv=0;lines=[];prev=[]
    for z,r in profile:
        ids=[]
        for t in np.arange(SIDES if r else 1)*(np.pi*2/SIDES):
            lines.append(f'v {r*np.cos(t):.9f} {r*np.sin(t):.9f} {z:.9f}')
            nv+=1;ids.append(nv)
        if prev:
            for j in range(SIDES):
                v,w=prev[j%len(prev)],prev[(j+1)%len(prev)]
                a,b=ids[j%len(ids)],ids[(j+1)%len(ids)]
                if v!=w:lines.append(f'f {v} {w} {a}')
                if a!=b:lines.append(f'f {w} {b} {a}')
        prev=ids
    Path(name+'.obj').write_text('\n'.join(lines)+'\n')
    path=Path(name+'.urdf').resolve()
    path.write_text(f"""<robot name="{name}"><link name="shell">
    <inertial><mass value="0.65"/><inertia ixx="0.0035" iyy="0.0035" izz="0.0007" ixy="0" iyz="0" ixz="0"/></inertial>
    <collision name="wall"><geometry><mesh filename="{name}.obj"/></geometry></collision></link></robot>""")
    return str(path)
def classify(p,m):
    x,y,z=np.moveaxis(p,-1,0);c=np.cos(m[...,2,None]);s=np.sin(m[...,2,None])
    u=x-m[...,0,None];w=z-m[...,1,None]
    local=np.stack([u*c-w*s,y,u*s+w*c],axis=-1)
    inside=clearance_mm(local)>=-.1
    r=np.hypot(x-CX,y)
    cup=(r<=np.interp(z,*CUP.T)+.0001)&(z>=CUP[0,0]-.0001)&(z<=TOP)
    return inside,cup,local
def solve():
    if not os.getenv("CUDA_VISIBLE_DEVICES","").startswith("GPU-") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError("Select one GPU by UUID with CUDA_VISIBLE_DEVICES")
    import torch,genesis as gs
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.05,0)
    gs.init(backend=gs.cuda,logging_level='warning',seed=146)
    assert gs.device.type=='cuda'
    n=1400;d=float(np.load("seed.npz")["d"])
    start=time.monotonic()
    trials=[(.131,120),(.14,122),(.145,124),(.15,126)]
    pilot="pilot" in sys.argv
    if pilot:trials=trials[:1]
    E=len(trials)
    print(gs.__version__,gs.device,torch.cuda.get_device_name(),trials)
    scene=gs.Scene(show_viewer=False,show_FPS=False,sim_options=gs.options.SimOptions(dt=1/HZ,substeps=1),
       rigid_options=gs.options.RigidOptions(enable_collision=True),coupler_options=gs.options.LegacyCouplerOptions(rigid_sph=True),
       sph_options=gs.options.SPHOptions(particle_size=d,lower_bound=(-.19,-.135,0.),upper_bound=(.49,.135,.46)))
    def vessel(path,pos,fixed):
        return scene.add_entity(gs.morphs.URDF(file=path,pos=pos,fixed=fixed,align=False,convexify=False,
            decimate=False,watertighten=None,visualization=False),material=gs.materials.Rigid(gravity_compensation=1.,needs_coup=True))
    bottle=vessel(shell('openPET',np.c_[H-111.5,R]*S*.001,-.122,.010),(0.,0.,BASE),False)
    glass=vessel(shell('glass',CUP,-.006,.010),(CX,0.,0.),True)
    water=scene.add_entity(gs.morphs.Box(size=(10*d,10*d,14*d),pos=(.34,0.,.15)),material=gs.materials.SPH.Liquid(rho=998.,mu=.0008,surface_tension=.072))
    scene.build(n_envs=E,env_spacing=(0,0))
    print('built',time.monotonic()-start,bottle.n_geoms,glass.n_geoms,water.get_particles_pos().shape)
    assert water.get_particles_pos().shape==(E,n,3)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda').contiguous()
    water.set_particles_pos(tensor(np.tile(np.load("seed.npz")["p"]+[0,0,BASE-.2],(E,1,1))))
    stop=80 if pilot else int(7.5*HZ)
    t=np.arange(stop+2)/HZ
    traj=np.stack([motion(t,*cfg) for cfg in trials],1)
    x,z,a=np.moveaxis(traj,-1,0);o=x*0
    q=tensor(np.stack([x,o,z,np.cos(a/2),o,np.sin(a/2),o],axis=-1))
    u,v,w=np.moveaxis(np.diff(traj,axis=0)*HZ,-1,0);o=u*0
    vel=tensor(np.stack([u,o,v,o,w,o],axis=-1))
    zero=vel[0]*0
    P=[];ticks=[]
    for j in range(-HZ//3,stop+1):
        k=max(0,j)
        bottle.set_qpos(q[k],zero_velocity=False)
        bottle.set_dofs_velocity(vel[k] if j>=0 else zero)
        if j>=0 and j%40==0:
            p=water.get_particles_pos().cpu().numpy().copy()
            assert np.isfinite(p).all() and water.get_particles_active().sum().item()==E*n
            P.append(p);ticks.append(j)
            if j%600==0:
                inside,cup,_=classify(p,traj[k])
                print(j,round(time.monotonic()-start,2),'in bottle',inside.sum(1),'in cup',cup.sum(1),'min z',p[:,:,2].min(1).round(4),flush=True)
        if j<stop:scene.step(update_visualizer=False)
    for k,trial in enumerate(trials):
        p=np.stack(P)[:,k];a=traj[ticks,k]
        inside,cup,l=classify(p,a)
        np.savez(('pilot.npz' if pilot else f'open{k}.npz'),world=p,motion=a,dt=1/HZ,ticks=ticks,mu=.0008,d=d,rho=998.,sigma=.072,S=S,trial=trial)
        print('saved',k,trial,inside[-1].sum(),cup[-1].sum(),'spill',(~(inside|cup))[-1].sum())
    print('DONE',time.monotonic()-start)
if __name__=='__main__':solve()
