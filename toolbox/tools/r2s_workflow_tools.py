"""Observation preparation, candidate provenance and planar identification."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, nint, number
from r2s_geometry_tools import vec
from r2s_physics_tools import evidence


def motion_derivatives(r):
    q=r.q
    fields(q,["time_s","positions_m","window"],["yaw_rad"])
    t=clocks(r,q["time_s"],7)
    N=len(t)
    delta=np.diff(t)
    dt=delta.mean()
    need(np.allclose(delta,dt,rtol=1e-4,atol=1e-10),"resample clock to uniform time before differentiating")
    x=r.array(q["positions_m"]).astype(float)
    need(x.ndim==2 and x.shape[0]==N and x.shape[1] in (2,3) and np.isfinite(x).all(),
         "expected finite N x 2 or N x 3 trajectory")
    w=nint(q["window"],5,min(301,N),"filter window")
    need(w%2==1,"window must be odd")
    result={}
    v=np.zeros(N,dtype=bool)
    v[w//2:N-w//2]=True
    for deriv,name in enumerate(("smoothed_m.npy","velocity_m_s.npy","acceleration_m_s2.npy")):
        result[name]=savgol_filter(x,w,3,deriv=deriv,delta=dt,axis=0)
        result[name][~v]=np.nan
    if "yaw_rad" in q:
        yaw=np.unwrap(vec(r,q["yaw_rad"],(N,),"yaw"))
        need(np.max(abs(np.diff(yaw)))<np.pi*.9,"ambiguous inter-frame yaw")
        for i,name in enumerate(("yaw_rad.npy","omega_rad_s.npy","alpha_rad_s2.npy")):
            result[name]=savgol_filter(yaw,w,3,deriv=i,delta=dt)
            result[name][~v]=np.nan
    result["valid.npy"]=v
    return dict(count=N,supported=int(v.sum()),dt_s=dt,
                scope="centered cubic smoothing for offline analysis; do not use across fit/holdout or to predict causally"),result


def capture_check(r):
    q=r.q
    fields(q,["streams","min_overlap_s","max_gap_s"])
    streams=q["streams"]
    need(isinstance(streams,dict) and 2<=len(streams)<=16,"two or more timestamp streams required")
    maxgap=number(q["max_gap_s"],1e-8,5,"gap limit")
    overlap=number(q["min_overlap_s"],0,100000,"required common duration")
    t0=[]
    t1=[]
    stats={}
    for name,s in streams.items():
        fields(s,["time_s","offset_s","clock_evidence"])
        need(isinstance(s["clock_evidence"],str) and s["clock_evidence"].strip(),"each stream needs clock evidence")
        t=clocks(r,s["time_s"])+number(s["offset_s"],-1e6,1e6,"time offset")
        need(np.all(np.diff(t)>0),"clock offset exceeds timestamp resolution")
        t0.append(t[0])
        t1.append(t[-1])
        dt=np.diff(t)
        stats[name]=dict(count=len(t),start_s=t[0],end_s=t[-1],largest_gap_s=dt.max(),
                         gaps_over_limit=int((dt>maxgap).sum()))
    left,right=max(t0),min(t1)
    warnings=[]
    if right<=left or right-left<overlap: warnings.append("insufficient common clock coverage")
    if any(a["gaps_over_limit"] for a in stats.values()): warnings.append("one or more streams have gaps")
    return dict(status="reject" if warnings else "candidate",issues=warnings,streams=stats,
                common_time_interval_s=[left,right] if right>left else None,
                scope="clock and coverage only; does not authenticate sensor calibration or estimate offsets"),{}


def material_prior(r):
    q=r.q
    fields(q,["object_id","predictions","evidence"],["minimum_support"])
    ev=evidence(q)
    need(isinstance(q["object_id"],str) and q["object_id"].strip(),"object identity required")
    rows=q["predictions"]
    need(isinstance(rows,list) and 1<=len(rows)<=100,"expected 1–100 external predictions")
    scores={}
    counts={}
    seen=set()
    for row in rows:
        fields(row,["source_id","probabilities"])
        key=row["source_id"]
        need(isinstance(key,str) and key.strip() and key not in seen,"unique source IDs required")
        seen.add(key)
        p=row["probabilities"]
        need(isinstance(p,dict) and 1<=len(p)<=64 and all(isinstance(k,str) and k.strip() for k in p),
             "expected labelled probabilities")
        values={k:number(x,0,1,"probability") for k,x in p.items()}
        need(abs(sum(values.values())-1)<1e-6,"probabilities per source must sum to 1")
        for k,x in values.items():
            scores[k]=scores.get(k,0.)+x
            counts[k]=counts.get(k,0)+(x>0)
    minimum=nint(q.get("minimum_support",1),1,len(rows),"minimum supporting predictions")
    ranked=[dict(label=k,mean_score=x/len(rows),sources=int(counts[k])) for k,x in scores.items()
            if counts[k]>=minimum]
    ranked.sort(key=lambda x:(-x["mean_score"],x["label"]))
    return dict(status="candidate" if ranked else "reject",object_id=q["object_id"],ranked=ranked,
                source_count=len(rows),evidence=ev, auto_writeback=False,
                scope="comparison of supplied scores in one shared label space; no material prediction or physical value inferred"),{}


def fit_planar_push(r):
    q=r.q
    fields(q,["train","holdout","min_speed_m_s","min_omega_rad_s","evidence"])
    ms=number(q["min_speed_m_s"],1e-6,5,"minimum translation speed")
    mw=number(q["min_omega_rad_s"],1e-6,10,"minimum rotation speed")
    def extract(x):
        fields(x,["velocity_xy_m_s","acceleration_xy_m_s2","force_xy_n","omega_rad_s","alpha_rad_s2","torque_nm"])
        v=r.array(x["velocity_xy_m_s"]).astype(float)
        need(v.ndim==2 and v.shape[1]==2 and 8<=len(v)<=100000 and np.isfinite(v).all(),"invalid velocity")
        a=vec(r,x["acceleration_xy_m_s2"],v.shape,"acceleration")
        f=vec(r,x["force_xy_n"],v.shape,"force")
        w,d,m=(vec(r,x[k],(len(v),),k) for k in ("omega_rad_s","alpha_rad_s2","torque_nm"))
        speed=np.linalg.norm(v,axis=1)
        good=speed>=ms
        yaw=np.abs(w)>=mw
        need(good.sum()>=8 and yaw.sum()>=8,"insufficient moving observations")
        X=np.c_[a[good].ravel(),(v[good]/speed[good,None]).ravel()]
        Y=np.c_[d[yaw],np.sign(w[yaw])]
        return X, f[good].ravel(),Y,m[yaw]
    A,y,B,z=extract(q["train"])
    C,h,D,j=extract(q["holdout"])
    need(not all(np.array_equal(a,b) for a,b in ((A,C),(y,h),(B,D),(z,j))),"holdout repeats training record")
    def fit(X,o,T,obs):
        scale=np.linalg.norm(X,axis=0)
        need((scale>0).all() and np.linalg.cond(X/scale)<1e4,"insufficient independent excitation")
        sol=lsq_linear(X/scale,o,bounds=(0,np.inf))
        fit=sol.x/scale
        need(sol.success and fit[0]>1e-10,"no supported positive inertia")
        return fit,np.sqrt(np.mean((X@fit-o)**2)),np.sqrt(np.mean((T@fit-obs)**2))
    P,rms1,rms2=fit(A,y,C,h)
    O,rms3,rms4=fit(B,z,D,j)
    return dict(status="candidate",mass_kg=P[0],translation_drag_n=P[1],yaw_inertia_kg_m2=O[0],rotation_drag_nm=O[1],
                train_force_rmse_n=rms1,holdout_force_rmse_n=rms2,train_torque_rmse_nm=rms3,
                holdout_torque_rmse_nm=rms4,evidence=evidence(q),
                scope="effective decoupled Coulomb friction model with calibrated net force/torque about known COM"),{}
