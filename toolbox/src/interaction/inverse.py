"""One horizontal translation or fixed-axis yaw, SI. Interval-integrated force balance."""
from pathlib import Path
import numpy as np
from r2s_core.contracts import need,read,digest,save,seal,verify

GRAVITY=9.80665
AXES={"slide":("mass_kg","mu_k",GRAVITY,.015),"yaw":("inertia_kg_m2","angular_decel_rad_s2",1.,.08)}


def slide_step(x,v,u,dt,inertia,drag):
    """Exact constant input, Coulomb resistance, static limit equals kinetic limit."""
    need(inertia>0 and dt>0 and drag>=0 and np.isfinite([x,v,u,dt,inertia,drag]).all(),"invalid state")
    drive=u/inertia
    if v:
        a=drive-np.sign(v)*drag
        if v*(v+a*dt)>0:
            return x+v*dt+.5*a*dt*dt,v+a*dt
        stop=-v/a
        x+=.5*v*stop
        dt-=stop
    a=np.sign(drive)*max(0.,abs(drive)-drag)
    return x+.5*a*dt*dt,a*dt


def design(record,axis):
    # A moving interval on a level surface. Exclude start, reversal and stiction.
    _,_,g,threshold=AXES[axis]
    v=np.asarray(record["velocity"],float)
    f=np.asarray(record["effort"],float)
    dt=float(record["dt_s"])
    need(0<dt<=.05 and v.ndim==1 and len(v)>3 and f.shape==(len(v)-1,) and
         np.isfinite(v).all() and np.isfinite(f).all(),"unknown clock, velocity or force")
    n=max(1,int(round(.04/dt)))
    rows=[]
    for i in range(0,len(v)-n,n):
        q=v[i:i+n+1]
        if np.min(q*np.sign(q[0]))>threshold:
            rows.append([f[i:i+n].mean(),-g*np.sign(q[0]),(q[-1]-q[0])/(dt*n)])
    return np.array(rows,float).reshape(-1,3)


def solve(parts):
    need(len(parts)>0 and min(map(len,parts))>=2,"insufficient moving intervals")
    rows=np.vstack(parts)
    a,b=rows[:,:2],rows[:,2]
    wt=np.concatenate([np.full(len(r),1./len(r)) for r in parts])
    norms=np.sqrt(wt@(a*a))
    need(np.all(norms>1e-10),"missing independent effort")
    normalized=a/norms
    condition=float(np.linalg.cond(np.sqrt(wt[:,None])*normalized))
    need(condition<25.,"effort and friction are confounded")
    robust=wt.copy()
    for _ in range(8):
        w=np.sqrt(robust)
        c=np.linalg.lstsq(w[:,None]*normalized,b*w,rcond=None)[0]/norms
        res=a@c-b
        scale=max(1e-6,1.4826*np.median(abs(res-np.median(res))))
        robust=wt/np.maximum(1.,abs(res)/(1.5*scale))
    need(c[0]>0 and c[1]>=0 and np.isfinite(c).all(),"nonphysical parameters")
    return np.array([1./c[0],c[1]]),condition,float(np.sqrt(wt@(res**2)/(wt@(b*b)+1e-14)))


def identify(payload):
    axis=payload["axis"]
    need(axis in AXES and payload["calibrated_si"] is True,"requires calibrated SI measurements")
    keys=AXES[axis][:2]
    data=payload["train"]
    need(len(data)>=3,"three independent excitation records required")
    parts={k:design(r,axis) for k,r in data.items()}
    val,cond,rel=solve(list(parts.values()))
    folds={k:solve([v for j,v in parts.items() if j!=k])[0] for k in parts}
    spread=np.max(abs(np.array(list(folds.values()))-val)/np.maximum(val,1e-9),axis=0)
    ok=rel<=.15 and max(spread)<=.20
    return dict(axis=axis,parameters=dict(zip(keys,val)),relative_rms=rel,condition=cond,
                windows={k:len(v) for k,v in parts.items()},leave_one_out=folds,
                max_relative_shift=spread,status="candidate" if ok else "unstable",
                model="1D Coulomb resistance, level slide or fixed-axis yaw. No write to approved database.")


def simulate(fit,job):
    need(fit["status"]=="candidate" and fit["axis"]==job["axis"],"fit unsuitable for this axis")
    k,r,g,_=AXES[fit["axis"]]
    m,d=fit["parameters"][k],g*fit["parameters"][r]
    x,v=job["initial"]
    need(len(job["effort"])>0,"empty input")
    state=[[x,v]]
    for u in job["effort"]:
        x,v=slide_step(x,v,u,job["dt_s"],m,d)
        state.append([x,v])
    return np.asarray(state)


def fit_si(source,dest):
    dest=Path(dest)
    model=identify(read(source))
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"si.json",model)
    anchor=seal(dest,dict(input=digest(source),code=digest(__file__)))
    print(model["status"],anchor)
    return anchor


def rollout_si(folder,anchor,control,dest):
    folder=Path(folder)
    need(verify(folder,anchor)["code"]==digest(__file__),"changed inverse solver")
    job=read(control)
    need(set(job)=={"axis","initial","dt_s","effort"},"control only")
    state=simulate(read(folder/"si.json"),job)
    return save(dest,dict(state=state,fit=anchor,control=digest(control)))
