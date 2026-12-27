"""Independent calibrated parameter and dynamics diagnostics."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, number, xyz
from r2s_geometry_tools import rigid, vec


def evidence(q):
    v=q["evidence"]
    need(isinstance(v,str) and v.strip(),"supply observation or control evidence")
    return v


def hinge_axis_fit(r):
    q=r.q
    fields(q,["world_from_body","evidence"],["min_sweep_deg"])
    poses=q["world_from_body"]
    need(isinstance(poses,list) and 3<=len(poses)<=2000,"supply 3–2000 metric poses")
    ts=np.asarray([rigid(r,x) for x in poses])
    rel=ts@np.linalg.inv(ts[0])
    R=rel[:,:3,:3]
    t=rel[:,:3,3]
    rv=Rotation.from_matrix(R).as_rotvec()
    limit=number(q.get("min_sweep_deg",7.),1,90,"minimum excitation")
    n=np.linalg.norm(rv,axis=1)
    need(np.max(n)>=np.deg2rad(limit) and np.sum(n>np.deg2rad(limit/2))>=2,"insufficient rotational excitation")
    _,_,Vt=np.linalg.svd(rv,full_matrices=False)
    axis=Vt[0]
    direction=rv[np.flatnonzero(n>np.deg2rad(limit/2))[0]]
    axis*=1 if direction@axis>=0 else -1
    B=np.concatenate([(np.eye(3)-R).reshape(-1,3),axis[None]])
    target=np.r_[t.ravel(),0.]
    p=np.linalg.lstsq(B,target,rcond=None)[0]
    angular=Rotation.from_matrix(np.swapaxes(R,1,2) @ Rotation.from_rotvec((rv@axis)[:,None]*axis).as_matrix()).magnitude()
    residual=np.linalg.norm(np.einsum("nij,j->ni",np.eye(3)-R,p)-t,axis=1)
    return dict(axis_world=axis, nearest_axis_point_to_world_origin_m=p,
                translation_rms_m=np.sqrt(np.mean(residual**2)), rotation_rms_deg=np.rad2deg(np.sqrt(np.mean(angular**2))),
                sweep_from_first_max_deg=np.rad2deg(n.max()), evidence=evidence(q),
                scope="candidate axis; judge residuals against measurement tolerance"),{
                "translation_residual_m.npy":residual,"rotation_residual_deg.npy":np.rad2deg(angular)}


def joint_resistance(r):
    q=r.q
    fields(q,["velocity_rad_s","coulomb_nm","viscous_nm_s_rad"],["deadband_rad_s"])
    v=r.array(q["velocity_rad_s"]).astype(float)
    need(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),"need finite velocities")
    c=number(q["coulomb_nm"],0,1e5,"Coulomb joint friction")
    b=number(q["viscous_nm_s_rad"],0,1e5,"viscous damping")
    d=number(q.get("deadband_rad_s",1e-6),0,1,"static deadband")
    valid=np.abs(v)>d
    y=np.full_like(v,np.nan)
    y[valid]=-c*np.sign(v[valid])-b*v[valid]
    return dict(valid_count=int(valid.sum()), scope="sliding torque opposing motion; static torque left unknown"),{
        "resistive_torque_nm.npy":y,"dissipated_power_w.npy":-y*v,"valid.npy":valid}


def joint_dynamics_fit(r):
    q=r.q
    fields(q,["train","holdout","min_speed_rad_s","evidence"])
    limit=number(q["min_speed_rad_s"],1e-7,10,"minimum speed")
    def build(x):
        fields(x,["speed_rad_s","acceleration_rad_s2","net_actuator_torque_nm"])
        a,b,c=(r.array(x[k]).astype(float) for k in ("speed_rad_s","acceleration_rad_s2","net_actuator_torque_nm"))
        need(a.shape==b.shape==c.shape and a.ndim==1 and len(a)<=100000 and
             np.isfinite(np.c_[a,b,c]).all(),"invalid torque record")
        mask=np.abs(a)>=limit
        X=np.c_[b[mask],a[mask],np.sign(a[mask]),np.ones(mask.sum())]
        need(len(X)>=8,"insufficient moving samples")
        return X,c[mask]
    X,y=build(q["train"])
    H,z=build(q["holdout"])
    need(X.shape!=H.shape or not(np.array_equal(X,H) and np.array_equal(y,z)),"holdout equals training record")
    need(np.min(X[:,1])<0<np.max(X[:,1]),"need both directions of motion")
    d=np.linalg.norm(X,axis=0)
    need((d>0).all() and np.linalg.cond(X/d)<=1e5,"insufficient excitation to identify separate coefficients")
    fit=lsq_linear(X/d,y,bounds=([0,0,0,-np.inf],np.inf))
    need(fit.success,"joint fitting did not converge")
    a,b,c,bias=fit.x/d
    need(a>1e-12,"fit has no supported positive inertia")
    return dict(inertia_kg_m2=a, viscous_nm_s_rad=b,coulomb_nm=c,bias_nm=bias,evidence=evidence(q),
                train_rmse_nm=np.sqrt(np.mean((X@(fit.x/d)-y)**2)),
                holdout_rmse_nm=np.sqrt(np.mean((H@(fit.x/d)-z)**2)),
                holdout_constant_rmse_nm=np.sqrt(np.mean((y.mean()-z)**2)),
                status="candidate",scope="known single axis; supplied net torque excludes independently modelled loads"),{}


def tilt_friction(r):
    q=r.q
    fields(q,["last_static_deg","first_sliding_deg","verified_slide_before_tip","evidence"])
    need(q["verified_slide_before_tip"] is True,"need verified sliding before tipping or loss of contact")
    lo=number(q["last_static_deg"],0,85,"last static tilt")
    hi=number(q["first_sliding_deg"],lo,85,"first sliding tilt")
    bounds=np.tan(np.deg2rad([lo,hi]))
    return dict(status="candidate", static_mu_interval=bounds, angular_bracket_deg=[lo,hi],
                evidence=evidence(q),scope="quasistatic tilting without other loads"),{}


def indentation_fit(r):
    q=r.q
    fields(q,["depth_m","normal_force_n","indenter_radius_m","poisson_ratio","hertz_assumptions","evidence"])
    need(q["hertz_assumptions"] is True,"requires a rigid spherical indenter, quasi-static loading and elastic half-space")
    a,b=(r.array(q[k]).astype(float) for k in ("depth_m","normal_force_n"))
    R=number(q["indenter_radius_m"],1e-6,2,"indenter radius")
    v=number(q["poisson_ratio"],-.9,.4999,"Poisson ratio")
    need(a.shape==b.shape and a.ndim==1 and len(a)>=6 and np.isfinite(np.c_[a,b]).all() and
         a[0]>=0 and a[-1]>0 and a[-1]<=.1*R and np.all(np.diff(a)>0) and np.all(b>=0),
         "need nonnegative forces and strictly increasing shallow indentation (depth <= 10% of radius)")
    x=(4/3)*np.sqrt(R)*a**1.5
    E=(x@b)/(x@x)
    pred=x*E
    err=np.sqrt(np.mean((pred-b)**2))
    good=E>0 and err<=.15*np.max(b)
    return dict(status="candidate" if good else "reject",young_pa=E*(1-v*v) if good else None,
                force_rms_n=err,evidence=evidence(q),scope="Hertz loading with known contact zero; no material label or viscoelastic fit"),{
                "fitted_force_n.npy":pred}


def fit_ballistic_track(r):
    q=r.q
    fields(q,["time_s","xyz_m","gravity_m_s2","evidence"])
    t=clocks(r,q["time_s"],6)
    X=vec(r,q["xyz_m"],(len(t),3),"world positions")
    g=vec(r,q["gravity_m_s2"],(3,),"known gravity")
    need(.1<=np.linalg.norm(g)<=25,"use known plausible gravity in a registered world frame")
    dt=t-t[0]
    need(dt[-1]>=.015,"free-flight segment too short")
    A=np.c_[np.ones(len(t)),dt]
    gravity=.5*dt[:,None]**2*g
    p0,v0=np.linalg.lstsq(A,X-gravity,rcond=None)[0]
    pred=A@np.stack([p0,v0])+gravity
    rms=np.sqrt(np.mean(np.sum((pred-X)**2,axis=1)))
    return dict(initial_m=p0,initial_velocity_m_s=v0,rms_m=rms,evidence=evidence(q),
                scope="known gravity, no contact detection; caller supplies free-flight samples"),{"fitted_m.npy":pred}


def momentum_to_twist(r):
    q=r.q
    fields(q,["mass_kg","inertia_body_kg_m2","world_from_body","momentum_world_kg_m_s","angular_momentum_world_kg_m2_s"])
    m=number(q["mass_kg"],1e-10,1e8,"mass")
    J=vec(r,q["inertia_body_kg_m2"],(3,3),"body inertia about COM")
    R=rigid(r,q["world_from_body"])[:3,:3]
    p=vec(r,q["momentum_world_kg_m_s"],(3,),"linear momentum")
    L=vec(r,q["angular_momentum_world_kg_m2_s"],(3,),"angular momentum about COM")
    eig=np.linalg.eigvalsh(J)
    need(np.allclose(J,J.T,rtol=1e-9,atol=1e-13) and eig[0]>0 and eig[2]<eig[0]*1e9 and
         eig[2]<=eig[:2].sum()*(1+1e-8),"invalid body inertia tensor")
    return dict(linear_m_s=p/m, angular_rad_s=R@np.linalg.solve(J,R.T@L)),{}


def gaussian_mass_integral(r):
    q=r.q
    fields(q,["centers_m","covariance_m2","density_at_center_kg_m3","amplitudes","evidence"])
    p=xyz(r,q["centers_m"],100000)
    C=vec(r,q["covariance_m2"],(len(p),3,3),"Gaussian covariances")
    d=vec(r,q["density_at_center_kg_m3"],(len(p),),"density")
    a=vec(r,q["amplitudes"],(len(p),),"amplitude")
    need(np.allclose(C,np.swapaxes(C,1,2),atol=1e-14,rtol=1e-10) and
         (np.linalg.eigvalsh(C)>0).all() and (d>=0).all() and ((0<=a)&(a<=1)).all(),
         "invalid covariance, density or amplitude")
    m=(2*np.pi)**1.5*np.sqrt(np.linalg.det(C))*a*d
    M=m.sum()
    need(M>0 and np.isfinite(M),"no positive mass")
    com=m@p/M
    delta=p-com
    Q=np.einsum("n,nij->ij",m,C)+delta.T@(m[:,None]*delta)
    inertia=np.trace(Q)*np.eye(3)-Q
    return dict(mass_kg=M,center_of_mass_m=com,inertia_about_com_kg_m2=inertia,evidence=evidence(q),
                status="candidate",scope="additive Gaussian density field; input weights are amplitudes, not calibrated optical opacity"),{
                    "component_mass_kg.npy":m}


def planar_wrench(r):
    q=r.q
    fields(q,["time_s","force_xy_n","point_xy_m","center_xy_m"],["velocity_xy_m_s","omega_rad_s"])
    t=clocks(r,q["time_s"])
    f=vec(r,q["force_xy_n"],(len(t),2),"planar forces")
    p=vec(r,q["point_xy_m"],(len(t),2),"application points")
    c=vec(r,q["center_xy_m"],(len(t),2),"centers of mass")
    lever=p-c
    torque=lever[:,0]*f[:,1]-lever[:,1]*f[:,0]
    integrate=lambda y: ((y[1:]+y[:-1])*.5*np.diff(t).reshape((-1,)+(1,)*(y.ndim-1))).sum(axis=0)
    out=dict(impulse_xy_n_s=integrate(f),angular_impulse_nm_s=integrate(torque), duration_s=t[-1]-t[0])
    data={"wrench.npy":np.c_[f,torque]}
    need(("velocity_xy_m_s" in q)==("omega_rad_s" in q),"supply both velocity and angular speed for work")
    if "omega_rad_s" in q:
        v=vec(r,q["velocity_xy_m_s"],(len(t),2),"center velocities")
        w=vec(r,q["omega_rad_s"],(len(t),),"angular speed")
        power=np.einsum("ni,ni->n",f,v)+torque*w
        out["work_j"]=integrate(power)
        data["power_w.npy"]=power
    return out,data


def fit_free_oscillation(r):
    q=r.q
    fields(q,["peak_time_s","peak_amplitude_m","mass_kg","evidence"])
    t=clocks(r,q["peak_time_s"],4)
    a=vec(r,q["peak_amplitude_m"],(len(t),),"peak amplitude")
    m=number(q["mass_kg"],1e-9,1e6,"oscillating mass")
    need((a>0).all(),"peaks must be measured above equilibrium with the same sign")
    T=np.diff(t)
    need(np.max(abs(T-T.mean()))<=.1*T.mean(),"peaks are not uniformly spaced same-sign cycles")
    B=np.c_[np.ones(len(t)), t-t[0]]
    y=np.log(a)
    beta=np.linalg.lstsq(B,y,rcond=None)[0]
    residual=np.sqrt(np.mean((B@beta-y)**2))
    dec=-beta[1]
    wn=np.hypot(2*np.pi/T.mean(),dec)
    good=dec>=-1e-9 and residual<=.15
    return dict(status="candidate" if good else "reject",stiffness_n_m=m*wn**2 if good else None,
                damping_n_s_m=2*m*max(0,dec) if good else None,log_amplitude_rms=residual,
                damped_hz=1/T.mean(),evidence=evidence(q),scope="single underdamped linear mode with known mass"),{}
