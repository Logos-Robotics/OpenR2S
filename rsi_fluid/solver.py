"""Only this module imports Genesis. All runs start in separate, newly created directories."""
import os
import numpy as np
from .model import ORIGIN, localize, require


def solve(case, key, ids, folder, backend, version):
    if backend=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    else:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES","")
        require(gpu.startswith("GPU-") and "," not in gpu, "select one available GPU by UUID before running")
    import torch
    import genesis as gs
    if backend=="cuda":
        require(torch.cuda.device_count()==1,"select one GPU")
        torch.cuda.set_per_process_memory_fraction(.05,0)
    gs.init(backend=gs.cpu if backend=="cpu" else gs.cuda, logging_level="warning",seed=146)
    require(gs.device.type==backend and gs.__version__==version,"unexpected Genesis runtime")
    v,cfg,mat = case.vessel,case.config,case.variants[key]
    n,d = case.resolution(key)
    initial = v.seeds(n,d)
    path = v.collider(folder,d)
    ticks = {i:case.tracks[i][2] for i in ids}
    stop = max(int(a[-1]) for a in ticks.values())
    motion = np.stack([case.sample(i,np.arange(stop+2)) for i in ids],axis=1)
    x,z,a = np.moveaxis(motion,-1,0)
    zero = x*0
    box = np.array(mat["box"])*d
    allocate = v.radius+box[0]/2+6*d
    half = np.max(np.abs(motion[:,:,:2]),axis=(0,1))+v.reach+6*d
    width = max(half[0],allocate+box[0]/2+5*d)
    depth = max(v.radius,box[1]/2)+6*d
    height = max(half[1],box[2]/2+5*d)
    require(width*depth*height/d**3 < 5e6,"motion too large for a single SPH domain")
    scene = gs.Scene(show_viewer=False,sim_options=gs.options.SimOptions(dt=1/case.hz,substeps=1),
        rigid_options=gs.options.RigidOptions(enable_collision=True),
        coupler_options=gs.options.LegacyCouplerOptions(rigid_sph=True),
        sph_options=gs.options.SPHOptions(particle_size=d,lower_bound=(-width,-depth,ORIGIN-height),
                                          upper_bound=(width,depth,ORIGIN+height)))
    bottle = scene.add_entity(gs.morphs.URDF(file=str(path),pos=(0.,0.,ORIGIN),fixed=False,
        align=False,convexify=False,decimate=False,watertighten=None,visualization=False),
        material=gs.materials.Rigid(gravity_compensation=1.,needs_coup=True))
    water = scene.add_entity(gs.morphs.Box(size=tuple(box),pos=(allocate,0.,ORIGIN)),
        material=gs.materials.SPH.Liquid(rho=cfg["rho"],mu=mat["mu"],surface_tension=cfg["sigma"]))
    scene.build(n_envs=len(ids),env_spacing=(0,0))

    def tensor(x):
        return torch.as_tensor(x,device=gs.device,dtype=torch.float32).contiguous()

    require(bottle.n_geoms==2 and water.get_particles_pos().shape==(len(ids),n,3), "bad scene size")
    water.set_particles_pos(tensor(np.tile(initial,(len(ids),1,1))))
    require(water.get_particles_active().sum().item()==n*len(ids),"inactive particles at startup")
    q = tensor(np.stack([x,zero,z+ORIGIN,np.cos(a/2),zero,np.sin(a/2),zero],axis=-1))
    u,w,b = np.moveaxis(np.diff(motion,axis=0)*case.hz,-1,0)
    vel = tensor(np.stack([u,u*0,w,u*0,b,u*0],axis=-1))
    rest = vel[0]*0
    at = {}
    for k,i in enumerate(ids):
        for frame,j in enumerate(ticks[i]):
            at.setdefault(j,[]).append((k,i,frame))
    arrays = {i:np.empty((len(ticks[i]),n,3),np.float32) for i in ids}
    warmup = max(1,round(cfg["settle_s"]*case.hz))
    for j in range(-warmup,stop+1):
        k = max(0,j)
        bottle.set_qpos(q[k],zero_velocity=False)
        bottle.set_dofs_velocity(vel[k] if j>=0 else rest)
        if j in at or j % max(1,case.hz//20)==0:
            p = water.get_particles_pos().cpu().numpy()
            c = v.clearance(localize(p,motion[k]))
            require(np.isfinite(c).all() and c.min()>=0,f"invalid or escaped particle at step {j}")
            require(water.get_particles_active().sum().item()==n*len(ids),"lost particles")
            for env,i,frame in at.get(j,[]):
                arrays[i][frame] = p[env]
        if j<stop:
            scene.step(update_visualizer=False)
    for k,i in enumerate(ids):
        np.savez(folder/f"clip{i}.npz", world=arrays[i],motion=motion[ticks[i],k],
            dt=1/case.hz,ticks=ticks[i],mu=mat["mu"],d=d,rho=cfg["rho"],sigma=cfg["sigma"],S=v.scale)
    return dict(genesis=gs.__version__,device=backend,seed=146,warmup_steps=warmup,
                active_particles_per_clip=n,steps=stop+warmup)
