"""Inverse models for drape, liquid and granular experiments with explicit assumptions."""
import numpy as np
from scipy.optimize import least_squares, lsq_linear

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, nint, number
from r2s_geometry_tools import vec
from r2s_physics_tools import evidence


def drape_silhouette(r):
    from scipy import ndimage
    q=r.q
    fields(q,["mask","center_uv","support_radius_px"],["flat_mask","px_to_m"])
    a=r.array(q["mask"])
    need(a.ndim==2 and a.size and np.isin(a,[0,1]).all(),"binary top-view silhouette required")
    a=a.astype(bool)
    p=vec(r,q["center_uv"],(2,),"support center")
    rad=number(q["support_radius_px"],1,max(a.shape),"support radius")
    need(a.sum()>=16 and a.sum()<a.size and not(a[0].any() or a[-1].any() or a[:,0].any() or a[:,-1].any()),
         "silhouette is empty, too small or clipped")
    _,cc=ndimage.label(a)
    need(cc==1,"expected a single connected silhouette")
    y,x=np.ogrid[:a.shape[0],:a.shape[1]]
    disk=(x-p[0])**2+(y-p[1])**2<=rad**2
    count=int(disk.sum())
    need(p[0]-rad>=0 and p[1]-rad>=0 and p[0]+rad<a.shape[1] and p[1]+rad<a.shape[0] and np.all(a[disk]),
         "known support disk must be in view and within silhouette")
    edge=a&~ndimage.binary_erosion(a)
    v,u=np.nonzero(edge)
    rho=np.hypot(u-p[0],v-p[1])
    out=dict(area_px2=int(a.sum()),support_area_px2=count,radial_boundary_px_p10_p50_p90=np.percentile(rho,[10,50,90]))
    if "px_to_m" in q:
        out["area_m2"]=a.sum()*number(q["px_to_m"],1e-8,1,"metric pixel scale")**2
    if "flat_mask" in q:
        f=r.array(q["flat_mask"])
        need(f.shape==a.shape and np.isin(f,[0,1]).all() and f.sum()>count and f.sum()>=a.sum() and
             not(f[0].any() or f[-1].any() or f[:,0].any() or f[:,-1].any()),"invalid unclipped flat specimen mask")
        out["drape_coefficient"]=(a.sum()-count)/(f.sum()-count)
    return out,{"boundary_uv.npy":np.c_[u,v]}


def fluid_viscosity_fit(r):
    q=r.q
    fields(q,["train","holdout","model","evidence"])
    model=q["model"]
    need(model in ("unforced_diffusion","pressure_corrected_navier_stokes"),"select the calibrated flow experiment")
    def prep(d):
        fields(d,["material_accel_m_s2","laplacian_velocity_per_m_s"],
               ["known_nonviscous_accel_m_s2"])
        a=r.array(d["material_accel_m_s2"]).astype(float)
        need(a.ndim==2 and a.shape[1] in (1,2,3) and 8<=len(a)<=200000 and np.isfinite(a).all(),
             "expected N x D finite calibrated acceleration")
        x=vec(r,d["laplacian_velocity_per_m_s"],a.shape,"velocity Laplacian").ravel()
        if model=="pressure_corrected_navier_stokes":
            need("known_nonviscous_accel_m_s2" in d,"need pressure/body-force acceleration or unforced diffusion experiment")
            a=a-vec(r,d["known_nonviscous_accel_m_s2"],a.shape,"known nonviscous acceleration")
        else:
            need("known_nonviscous_accel_m_s2" not in d,"unforced diffusion must exclude additional loads")
        return x,a.ravel()
    x,y=prep(q["train"])
    h,z=prep(q["holdout"])
    need(x.shape!=h.shape or not(np.array_equal(x,h) and np.array_equal(y,z)),"holdout repeats training")
    need(np.linalg.norm(x)>1e-7 and np.linalg.norm(h)>1e-7,"insufficient measured velocity curvature")
    nu=(x@y)/(x@x)
    need(np.isfinite(nu) and nu>0,"data do not support a positive viscosity")
    return dict(status="candidate",kinematic_viscosity_m2_s=nu,train_rmse_m_s2=np.sqrt(np.mean((nu*x-y)**2)),
                holdout_rmse_m_s2=np.sqrt(np.mean((nu*h-z)**2)),
                holdout_zero_rmse_m_s2=np.sqrt(np.mean(z**2)),evidence=evidence(q),
                scope="single known Newtonian viscosity with calibrated flow derivatives and separate load terms"),{}


def sphere_terminal_viscosity(r):
    q=r.q
    fields(q,["time_s","position_m","down_direction","radius_m","sphere_density_kg_m3","fluid_density_kg_m3",
              "gravity_m_s2","terminal_unbounded_verified","evidence"])
    t=clocks(r,q["time_s"],8)
    p=vec(r,q["position_m"],(len(t),3),"metric sphere positions")
    n=vec(r,q["down_direction"],(3,),"down direction")
    need(abs(np.linalg.norm(n)-1)<1e-6 and q["terminal_unbounded_verified"] is True,
         "verify terminal motion far from container walls")
    R=number(q["radius_m"],1e-7,.2,"sphere radius")
    a=number(q["sphere_density_kg_m3"],1,40000,"sphere density")
    b=number(q["fluid_density_kg_m3"],1,30000,"fluid density")
    g=number(q["gravity_m_s2"],.001,40,"gravity")
    need(a>b,"need a sphere denser than its fluid")
    elapsed=t-t[0]
    A=np.c_[np.ones(len(t)),elapsed]
    v=np.linalg.lstsq(A,p,rcond=None)[0][1]
    y=p@n
    speed=v@n
    need(speed>1e-8 and np.linalg.norm(v-speed*n)<=.05*speed,"unsupported downward terminal motion")
    rms=np.sqrt(np.mean((A@np.linalg.lstsq(A,y,rcond=None)[0]-y)**2))
    need(rms<=.05*speed*elapsed[-1],"segment does not resemble steady descent")
    mu=2*(a-b)*g*R*R/(9*speed)
    reynolds=b*speed*(2*R)/mu
    need(reynolds<=.1,"Reynolds number exceeds the Stokes validity limit")
    return dict(status="candidate",dynamic_viscosity_pa_s=mu,reynolds=reynolds,
                terminal_speed_m_s=speed,trajectory_rms_m=rms,evidence=evidence(q),
                scope="terminal Stokes drag on an isolated sphere in a Newtonian fluid"),{}


def repose_profile(r):
    q=r.q
    fields(q,["left_xy_m","right_xy_m","evidence"],["max_fit_rms_m","min_slope_deg"])
    floor=number(q.get("min_slope_deg",2.),.05,60,"minimum inclination")
    cap=number(q.get("max_fit_rms_m",.002),1e-7,1,"fit RMS tolerance")
    y={}
    for name,sign in (("left",1),("right",-1)):
        p=r.array(q[name+"_xy_m"]).astype(float)
        need(p.ndim==2 and p.shape[1]==2 and 6<=len(p)<=30000 and np.isfinite(p).all() and np.ptp(p[:,0])>1e-5,
             "use metric surface points with horizontal span")
        x,z=p.T
        A=np.c_[np.ones(len(p)),x-x.mean()]
        coef=np.linalg.lstsq(A,z,rcond=None)[0]
        fit=least_squares(lambda b:(A@b-z)/cap,coef,loss="soft_l1")
        err=np.sqrt(np.mean((A@fit.x-z)**2))
        angle=np.rad2deg(np.arctan(sign*fit.x[1]))
        need(fit.success and floor<=angle<=80 and err<=cap,"selected side is not a valid sloping surface")
        y[name]=dict(angle_deg=angle,rms_m=err)
    angle=(y["left"]["angle_deg"]+y["right"]["angle_deg"])/2
    return dict(mean_repose_deg=angle,sides=y,side_difference_deg=abs(y["left"]["angle_deg"]-y["right"]["angle_deg"]),
                evidence=evidence(q),scope="observed macroscopic angle; particle friction is not determined by angle alone"),{}


def local_identifiability(r):
    q=r.q
    fields(q,["parameter_names","nominal","plus","minus","steps","parameter_scales","noise_std"])
    names=q["parameter_names"]
    need(isinstance(names,list) and 1<=len(names)<=32 and all(isinstance(x,str) and x.strip() for x in names)
         and len(set(names))==len(names),"supply unique parameter names")
    s=len(names)
    y=r.array(q["nominal"]).astype(float)
    need(y.ndim==1 and s<=len(y)<=100000 and np.isfinite(y).all(),"need finite nominal observation vector")
    a=vec(r,q["plus"],(len(y),s),"positive perturbations")
    b=vec(r,q["minus"],(len(y),s),"negative perturbations")
    h=vec(r,q["steps"],(s,),"steps")
    p=vec(r,q["parameter_scales"],(s,),"parameter scales")
    noise=vec(r,q["noise_std"],y.shape,"measurement uncertainty")
    need((h>0).all() and (p>0).all() and (noise>0).all(),"steps, scales and noise must be positive")
    A=(a-b)/(2*h)*p/noise[:,None]
    nl=(a+b-2*y[:,None])*p/(2*h*noise[:,None])
    _,sing,V=np.linalg.svd(A,full_matrices=False)
    rank=int((sing>max(1e-9,1e-6*sing.max())).sum())
    return dict(singular_values=sing,numerical_rank=rank,above_noise_rank=int((sing>=1).sum()),parameters=names,
                scaled_condition=sing[0]/sing[-1] if rank==s else None,
                weakest_direction=V[-1],max_relative_curvature_ratio=np.max(np.linalg.norm(nl,axis=0)/np.maximum(np.linalg.norm(A,axis=0),1e-20)),
                scope="local finite-difference diagnostic; scaling and noise model supplied by caller"),{
                "scaled_jacobian.npy":A,"right_singular_vectors.npy":V}
