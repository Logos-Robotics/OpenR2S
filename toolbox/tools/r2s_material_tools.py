"""Local constitutive, forward and interaction tools with explicit physical scopes."""
import itertools

import numpy as np

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, nint, number, xyz
from r2s_geometry_tools import vec
from r2s_physics_tools import evidence


def matrices(r, value):
    a=r.array(value).astype(float)
    need(a.ndim==3 and a.shape[1:]==(3,3) and 1<=len(a)<=100000 and np.isfinite(a).all(),
         "expected N x 3 x 3 finite matrices")
    return a


def lame(q):
    E=number(q["young_pa"],1e-5,1e13,"Young modulus")
    nu=number(q["poisson_ratio"],-.9,.499,"Poisson ratio")
    return E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))


def linear_elastic_stress(r):
    q=r.q
    fields(q,["strain","young_pa","poisson_ratio"])
    e=matrices(r,q["strain"])
    need(np.allclose(e,e.swapaxes(1,2),rtol=0,atol=1e-10) and np.linalg.norm(e,axis=(1,2)).max()<=.1,
         "use symmetric infinitesimal strains (Frobenius norm <= 0.1)")
    mu,lam=lame(q)
    sigma=2*mu*e+lam*np.trace(e,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    energy=.5*np.einsum("nij,nij->n",sigma,e)
    return dict(count=len(e), max_energy_density_j_m3=energy.max()),{"cauchy_pa.npy":sigma,"energy_density_j_m3.npy":energy}


def elastic_kirchhoff(F,mu,lam):
    U,s,Vt=np.linalg.svd(F)
    J=np.linalg.det(F)
    need(np.all((J>1e-6)&(J<1000)) and np.all(s[:,-1]>1e-4),"inverted or badly conditioned deformation")
    R=U@Vt
    tau=2*mu*((F-R)@F.swapaxes(1,2))+lam*(J*(J-1))[:,None,None]*np.eye(3)
    energy=mu*np.sum((F-R)**2,axis=(1,2))+.5*lam*(J-1)**2
    return tau,energy,J


def corotated_stress(r):
    q=r.q
    fields(q,["deformation_gradient","young_pa","poisson_ratio"])
    F=matrices(r,q["deformation_gradient"])
    mu,lam=lame(q)
    need(lam>=0,"this fixed-corotated kernel requires nonnegative Poisson ratio")
    tau,W,J=elastic_kirchhoff(F,mu,lam)
    return dict(count=len(F),volume_ratio_bounds=[J.min(),J.max()]), {
        "kirchhoff_pa.npy":tau,"cauchy_pa.npy":tau/J[:,None,None],"energy_density_j_m3.npy":W}


def project_log_strain(r):
    q=r.q
    fields(q,["deformation_gradient","max_deviatoric_log_norm"])
    F=matrices(r,q["deformation_gradient"])
    cap=number(q["max_deviatoric_log_norm"],0,3,"strain cap")
    U,s,Vt=np.linalg.svd(F)
    need((np.linalg.det(F)>1e-8).all() and (s[:,-1]>1e-6).all() and (s[:,0]<1e6).all(),"inverted or singular F")
    e=np.log(s)
    mean=e.mean(1,keepdims=True)
    dev=e-mean
    old=np.linalg.norm(dev,axis=1)
    factor=np.minimum(1,cap/np.maximum(old,1e-25))
    out=(U*np.exp(mean+factor[:,None]*dev)[:,None,:])@Vt
    return dict(count=len(F),projected=int(np.sum(old>cap+1e-12)),max_norm_before=old.max(),
                max_norm_after=np.max(old*factor),scope="volume-preserving logarithmic deviatoric clamp; no sand pressure law"),{
                "projected_gradient.npy":out}


def spring_rollout(r):
    q=r.q
    fields(q,["points_m","velocities_m_s","mass_kg","edges","rest_m","stiffness_n_m","damping_n_s_m",
              "fixed","dt_s","steps","gravity_m_s2"])
    x=xyz(r,q["points_m"],10000)
    v=vec(r,q["velocities_m_s"],x.shape,"velocities")
    m=vec(r,q["mass_kg"],(len(x),),"masses")
    fix=vec(r,q["fixed"],(len(x),),"fixed mask")
    g=vec(r,q["gravity_m_s2"],(3,),"gravity")
    need((m>0).all() and np.isin(fix,[0,1]).all(),"invalid masses or fixed nodes")
    fix=fix.astype(bool)
    e=r.array(q["edges"])
    need(e.dtype.kind in "iu" and e.ndim==2 and e.shape[1]==2 and 1<=len(e)<=50000 and
         ((0<=e)&(e<len(x))).all() and (e[:,0]!=e[:,1]).all() and
         len(np.unique(np.sort(e,axis=1),axis=0))==len(e),"invalid or duplicate edges")
    L0,k,c=(vec(r,q[a],(len(e),),a) for a in ("rest_m","stiffness_n_m","damping_n_s_m"))
    need((L0>0).all() and (k>=0).all() and (c>=0).all(),"invalid spring coefficients")
    dt=number(q["dt_s"],1e-7,.1,"time step")
    steps=nint(q["steps"],1,20000,"steps")
    need((steps+1)*len(x)<=1_000_000 and steps*len(e)<=8_000_000,"rollout size exceeds CPU budget")
    i,j=e.T
    K=np.bincount(e.ravel(),weights=np.repeat(k,2),minlength=len(x))
    C=np.bincount(e.ravel(),weights=np.repeat(c,2),minlength=len(x))
    need(np.max(dt*np.sqrt(K/m),initial=0)<.4 and np.max(dt*C/m,initial=0)<.4,
         "decrease integration step for these stiffnesses and damping")
    v[fix]=0
    Y=np.empty((steps+1,*x.shape))
    energy=np.empty(steps+1)
    for s in range(steps+1):
        u=x[j]-x[i]
        L=np.linalg.norm(u,axis=1)
        need((L>1e-9).all() and np.isfinite(L).all(),"spring endpoints approached singularity")
        Y[s]=x
        energy[s]=.5*np.dot(k,(L-L0)**2)+.5*np.sum(m[:,None]*v*v)-m@(x@g)
        if s==steps: break
        unit=u/L[:,None]
        axial=np.einsum("ni,ni->n",v[j]-v[i],unit)
        spring=(k*(L-L0)+c*axial)[:,None]*unit
        force=m[:,None]*g
        np.add.at(force,i,spring)
        np.add.at(force,j,-spring)
        v+=dt*force/m[:,None]
        v[fix]=0
        x+=dt*v
    return dict(nodes=len(x),steps=steps,dt_s=dt,initial_energy_j=energy[0],final_energy_j=energy[-1],
                scope="semi-implicit pinned spring network with gravity, no collisions"),{
                "trajectory_m.npy":Y,"energy_j.npy":energy,"final_velocity_m_s.npy":v}


def mpm_step(r):
    q=r.q
    fields(q,["points_m","velocities_m_s","mass_kg","volume0_m3","deformation_gradient","young_pa","poisson_ratio",
              "cell_m","dt_s","gravity_m_s2","grid_shape","origin_m"])
    x=xyz(r,q["points_m"],20000)
    v=vec(r,q["velocities_m_s"],x.shape,"velocity")
    m=vec(r,q["mass_kg"],(len(x),),"mass")
    V=vec(r,q["volume0_m3"],(len(x),),"rest volume")
    F=matrices(r,q["deformation_gradient"])
    need(len(F)==len(x) and (m>0).all() and (V>0).all(),"invalid particle states")
    g=vec(r,q["gravity_m_s2"],(3,),"gravity")
    origin=vec(r,q["origin_m"],(3,),"grid origin")
    shape=q["grid_shape"]
    need(isinstance(shape,list) and len(shape)==3,"expected list of three grid dimensions")
    shape=tuple(nint(a,3,80,"grid dimension") for a in shape)
    h=number(q["cell_m"],1e-6,10,"grid cell size")
    dt=number(q["dt_s"],1e-8,.1,"time step")
    mu,lam=lame(q)
    need(lam>=0,"requires nonnegative Poisson ratio")
    wave=np.sqrt((lam+2*mu)*V/m)
    need(dt*(np.linalg.norm(v,axis=1).max()+wave.max())/h<.4,"decrease time step or enlarge grid cells")
    z=(x-origin)/h
    need(((z>=0)&(z<np.array(shape)-1)).all(),"particles outside usable grid interior")
    base=np.floor(z).astype(int)
    u=z-base
    tau,_,_=elastic_kirchhoff(F,mu,lam)
    volume=np.prod(shape)
    mass=np.zeros(volume)
    mom=np.zeros((volume,3))
    force=np.zeros((volume,3))
    offsets=[]
    for off in itertools.product((0,1),repeat=3):
        o=np.array(off)
        j=np.ravel_multi_index((base+o).T, shape)
        w=np.where(o,u,1-u)
        w0=w.prod(axis=1)
        grad=(np.stack([w[:,1]*w[:,2],w[:,0]*w[:,2],w[:,0]*w[:,1]],axis=1)*(2*o-1))/h
        np.add.at(mass,j,w0*m)
        np.add.at(mom,j,(w0*m)[:,None]*v)
        np.add.at(force,j,-V[:,None]*np.einsum("nij,nj->ni",tau,grad))
        offsets.append((j,w0,grad))
    active=mass>0
    need((np.linalg.norm(force[~active],axis=1)<=1e-10).all(),
         "stress reaches inactive grid nodes; shift particles away from exact cell faces")
    vel=np.zeros_like(mom)
    vel[active]=(mom[active]+dt*force[active])/mass[active,None]+dt*g
    vn=np.zeros_like(v)
    gradv=np.zeros_like(F)
    for j,w0,grad in offsets:
        vn+=w0[:,None]*vel[j]
        gradv+=vel[j,:,None]*grad[:,None,:]
    Fn=(np.eye(3)+dt*gradv)@F
    xn=x+dt*vn
    new_grid=(xn-origin)/h
    need(((new_grid>=0)&(new_grid<np.array(shape)-1)).all() and
         (np.linalg.det(Fn)>1e-6).all(),"step leaves domain or inverts particle")
    need(dt*np.linalg.norm(gradv,axis=(1,2)).max()<.25,"excessive velocity gradient; decrease time step")
    return dict(count=len(x),grid_nodes=int(active.sum()),mass_kg=m.sum(),
                grid_mass_error_kg=mass.sum()-m.sum(),
                momentum_change_kg_m_s=m@(vn-v),
                scope="one explicit stress-coupled PIC MPM step; no walls, friction, plasticity or adaptive integration"),{
        "points_m.npy":xn,"velocity_m_s.npy":vn,"deformation_gradient.npy":Fn}


def deformation_edges(r):
    q=r.q
    fields(q,["rest_m","deformed_m","edges"])
    a,b=(xyz(r,q[k]) for k in ("rest_m","deformed_m"))
    e=r.array(q["edges"])
    need(a.shape==b.shape and e.ndim==2 and e.shape[1]==2 and e.dtype.kind in "iu" and
         1<=len(e)<=500000 and np.all((e>=0)&(e<len(a))),"expected matched vertices and valid edges")
    i,j=e.T
    x=np.linalg.norm(a[i]-a[j],axis=1)
    y=np.linalg.norm(b[i]-b[j],axis=1)
    need((x>1e-9).all(),"rest edge has zero length")
    strain=y/x-1
    return dict(count=len(e), median_strain=np.median(strain), abs_strain_p95=np.percentile(abs(strain),95)),{
        "edge_strain.npy":strain,"rest_length_m.npy":x,"deformed_length_m.npy":y}


def friction_cone(r):
    q=r.q
    fields(q,["forces_n","outward_normals","friction"])
    f,n=(xyz(r,q[k]) for k in ("forces_n","outward_normals"))
    mu=number(q["friction"],0,5,"friction coefficient")
    need(f.shape==n.shape and np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-6,rtol=0),
         "normals must be unit vectors matched to forces on the object")
    normal=-np.einsum("ij,ij->i",f,n)
    shear=np.linalg.norm(f+normal[:,None]*n,axis=1)
    valid=normal>1e-9
    reserve=mu*normal-shear
    inside=valid&(reserve>=-1e-9)
    return dict(compressive=int(valid.sum()),inside=int(inside.sum()),friction=mu),{
        "inside.npy":inside,"normal_load_n.npy":normal,"tangential_load_n.npy":shear,"reserve_n.npy":reserve}


def grasp_transfer_score(r):
    q=r.q
    fields(q,["time_s","object_xyz_m","left_n","right_n","release_s","target_xyz_m","min_lift_m",
              "min_contact_n","placement_tol_m","settle_s","max_settle_speed_m_s","max_gap_s"])
    t=clocks(r,q["time_s"],6)
    p=vec(r,q["object_xyz_m"],(len(t),3),"object positions")
    a,b=(vec(r,q[x],(len(t),),x) for x in ("left_n","right_n"))
    need((a>=0).all() and (b>=0).all(),"contact readings must be nonnegative")
    target=vec(r,q["target_xyz_m"],(3,),"target")
    release=number(q["release_s"],t[0],t[-1],"release time")
    lift=number(q["min_lift_m"],1e-6,2,"minimum lift")
    contact=number(q["min_contact_n"],1e-6,1e5,"minimum paired contact")
    tol=number(q["placement_tol_m"],1e-6,2,"placement tolerance")
    duration=number(q["settle_s"],1e-4,10,"settling window")
    speed=number(q["max_settle_speed_m_s"],1e-6,5,"settling speed")
    gap=number(q["max_gap_s"],1e-6,1,"maximum observation gap")
    dt=np.diff(t)
    need((dt<=gap).all() and (t[-1]-duration>=release),"need gap-free record and full post-release observation")
    z=p[:,2]-p[0,2]
    supported=(t<release)&(z>=lift)&(a>=contact)&(b>=contact)
    j=np.searchsorted(t,t[-1]-duration,side="right")-1
    tail_err=np.linalg.norm(p[j:]-target,axis=1)
    tail_speed=np.linalg.norm(np.diff(p[j:],axis=0),axis=1)/dt[j:]
    no_contact=np.all((a[j:]<contact)&(b[j:]<contact))
    passes=dict(sustained_supported_lift=bool(np.any(supported[1:]&supported[:-1])),
                placed=bool(np.max(tail_err)<=tol),rested=bool(np.max(tail_speed)<=speed),detached=bool(no_contact))
    return dict(passed=all(passes.values()),checks=passes,peak_lift_m=z.max(),final_error_m=tail_err[-1],
                settle_max_speed_m_s=tail_speed.max(),scope="position and paired force only; no orientation or task causality claim"),{}
