"""Action-level acceptance checks. Distances are relative, no frame-wise target loss."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from r2s_core.contracts import need,read,save,digest

POLICY=dict(version="dynamic-response-1.3",position_weight=0.,tilt_down_deg=65.,tilt_up_deg=12.,
            rock_deg=15.,excursion_floor_D=.02,direction_deg=35.,min_speed_drop=.15,phase_fraction=.25,min_excursion_D=.20,
            axis_deg=30.,frequency_fraction=.25,amplitude_ratio=[.5,2.],
            max_residual_fraction=.30,min_coverage=.65)


def angle(a,b,unsigned=False):
    s=np.linalg.norm(a)*np.linalg.norm(b)
    if s<1e-9:return 180.
    x=a@b/s
    return float(np.degrees(np.arccos(np.clip(abs(x) if unsigned else x,-1.,1.))))


def verdict(**checks):
    return dict(checks={k:bool(v) for k,v in checks.items()},status="pass" if all(checks.values()) else "fail")


def speed(x):
    # Use only observed intervals. Smoothing the endpoint positions biases even
    # constant velocity towards an apparent stop. Compare disjoint robust windows.
    v=np.linalg.norm(x[2:]-x[:-2],axis=1)*.5
    width=max(3,len(v)//6)
    med=np.median(np.lib.stride_tricks.sliding_window_view(v,width),axis=1)
    peak=int(np.argmax(med[:-width]))
    top=float(med[peak])
    ratio=float(med[-1])/max(top,1e-10)
    # Slowdown time and whether it ever approaches rest are diagnostics only.
    stop=next((j for j in range(peak+1,len(v)-2) if max(v[j:j+3])<=.25*top),None)
    return dict(peak_frame=peak+width//2+1,slow_frame=None if stop is None else stop+1,
                slow_fraction=None if stop is None else (stop+1)/(len(x)-1),
                terminal_ratio=ratio,decelerating=bool(top>1.e-8 and ratio<=1-POLICY["min_speed_drop"]))


def push(a,b):
    na,nb=a[-1]-a[0],b[-1]-b[0]
    if np.linalg.norm(na)<POLICY["excursion_floor_D"]:return dict(status="unknown",reason="little reference displacement")
    delta=angle(na,nb)
    r,s=speed(a),speed(b)
    gap=None if None in (r["slow_fraction"],s["slow_fraction"]) else abs(r["slow_fraction"]-s["slow_fraction"])
    errors=np.linalg.norm((b-b[0])-(a-a[0]),axis=1)
    return dict(angle_deg=delta,ref=r,sim=s,scope="planar_only",diagnostics=dict(slow_fraction_gap=gap,
                ade_D=float(errors.mean()),fde_D=float(errors[-1]),ref_travel_D=float(np.linalg.norm(na)),
                sim_travel_D=float(np.linalg.norm(nb))),
                **verdict(direction=delta<=POLICY["direction_deg"],
                          deceleration=r["decelerating"] and s["decelerating"] and np.linalg.norm(nb)>=POLICY["excursion_floor_D"]))


def phases(seq):
    n=len(seq)
    x=gaussian_filter1d(seq,max(.8,n*.018))
    x=x-np.median(x[:max(2,n//10)])
    idx=int(np.argmax(x))
    after=float(np.median(x[-max(2,n//10):]))
    h=float(x[idx])
    return dict(excursion=h,peak_fraction=idx/(n-1),recovery=(h-after)/max(h,1e-9),
                up_then_down=bool(.06<idx/(n-1)<.95 and h>=POLICY["min_excursion_D"] and after<.5*h))


def lift(a,b):
    r,s=phases(a),phases(b)
    if not r["up_then_down"]:return dict(status="unknown",reason="reference phases obscured",ref=r,sim=s)
    return dict(ref=r,sim=s,**verdict(ordered=s["up_then_down"],
               peak_timing=abs(r["peak_fraction"]-s["peak_fraction"])<=POLICY["phase_fraction"]))


def wave(x,t):
    # Least squares on available samples only. No interpolation across occlusion.
    good=np.isfinite(x).all(1)
    if good.mean()<POLICY["min_coverage"] or good.sum()<12:return None
    u=t[good]
    z=x[good]-x[good].mean(0)
    if np.linalg.norm(z)<1e-6:return None
    axis=np.linalg.svd(z,full_matrices=False)[2][0]
    y=z@axis
    best=None
    for f in np.arange(.5,4.01,.025):
        if (u[-1]-u[0])*f<1.45:continue
        q=2*np.pi*f*u
        w=np.column_stack((np.cos(q),np.sin(q),np.ones_like(q)))
        coef=np.linalg.lstsq(w,y,rcond=None)[0]
        loss=float(np.mean((w@coef-y)**2))
        if best is None or loss<best[0]:best=loss,f,coef
    if best is None:return None
    loss,f,c=best
    return dict(axis=axis,hz=f,amplitude=float(np.linalg.norm(c[:2])),
                explained=1-loss/np.var(y),coverage=good.mean())


def shake(a,b,fps):
    t=np.arange(len(a))/fps
    r,s=wave(a,t),wave(b,t)
    if r is None or r["amplitude"]<.05 or r["explained"]<.45:
        return dict(status="unknown",ref=r,sim=s,reason="weak reference")
    if s is None:return dict(status="fail",ref=r,sim=s,reason="no oscillation")
    d=angle(r["axis"],s["axis"],True)
    ratio=s["amplitude"]/r["amplitude"]
    df=abs(s["hz"]/r["hz"]-1)
    low,high=POLICY["amplitude_ratio"]
    return dict(ref=r,sim=s,axis_deg=d,relative_frequency_error=df,amplitude_ratio=ratio,
        **verdict(axis=d<=POLICY["axis_deg"],frequency=df<=POLICY["frequency_fraction"],
                  amplitude=low<=ratio<=high,periodic=s["explained"]>=.45))


def recover(x,on,minimum):
    need(len(x)==len(on) and len(x)>=10 and np.isfinite(x).all(),"bad squeeze data")
    idx=np.flatnonzero(on)
    if len(idx)<3 or idx[0]<3 or idx[-1]>=len(x)-3:return dict(status="unknown",reason="no load cycle")
    base=np.median(x[:idx[0]])
    peak=np.percentile(x[on]-base,95)
    residual=abs(np.median(x[idx[-1]+1:][-max(3,len(x)//12):])-base)
    return dict(loaded_peak=peak,residual=residual,recovered_fraction=1-residual/max(peak,1e-9),
            **verdict(compression=peak>=minimum,recovery=residual<=POLICY["max_residual_fraction"]*peak))


def impact(time,z,v,force,mass):
    idx=np.flatnonzero(force>.1*mass*9.80665)
    if not len(idx):return dict(status="fail",reason="no contact")
    i=idx[0]
    if i<3 or i>=len(z)-3:return dict(status="unknown",reason="incomplete drop")
    t=time[:i]-time[0]
    g=-np.polyfit(t,v[:i],1)[0]
    peak=max(force)/(mass*9.80665)
    # A descending trajectory that teleports to zero must not count as a verified impact.
    spans=np.diff(time)
    continuous=np.max(abs(np.diff(z)-spans*(v[:-1]+v[1:])*.5))<.001
    rest=time>time[-1]-.1
    return dict(contact_s=time[i]-time[0],peak_weight_ratio=peak,flight_g=g,
                min_height_m=np.min(z),impact_speed_m_s=-v[i-1],
                **verdict(free_fall=8.8<g<10.8 and z[0]-z[i]>.005 and v[i-1]<-.15,
                          contact=peak>1.5 and abs(z[i])<.003,nonpenetration=min(z)>-.003,
                          continuous=continuous,settling=max(abs(v[rest]))<.05 and max(abs(z[rest]))<.003 and time[-1]-time[i]>=.1))


def posture(tilt):
    """Absolute angle from vertical, order preserved. Require evidence at both ends."""
    z=np.asarray(tilt,float)
    need(z.ndim==1 and len(z)>=8 and not np.isinf(z).any() and
         np.all((z[np.isfinite(z)]>=0)&(z[np.isfinite(z)]<=180)),"tilt magnitude in degrees")
    w=max(3,len(z)//8)
    coverage=float(np.isfinite(z).mean())
    if coverage<.8 or not np.isfinite(z[:3]).all() or not np.isfinite(z[-w:]).all():
        return dict(state="unknown",coverage=coverage)
    if np.median(z[:3])>=POLICY["tilt_down_deg"]:
        return dict(state="unknown",coverage=coverage,reason="already down at start")
    end=z[-w:]
    # Two adjacent measurements distinguish a real excursion from a one-frame outlier.
    high=float(np.nanmax(np.minimum(z[1:],z[:-1])))
    state="unknown"
    if np.all(end>=POLICY["tilt_down_deg"]):state="fallen"
    if np.all(end<=POLICY["tilt_up_deg"]):
        if high>=POLICY["rock_deg"]:state="recovered"
        elif high<=POLICY["tilt_up_deg"]:state="upright"
    return dict(state=state,peak_deg=float(np.nanmax(z)),sustained_peak_deg=high,last_deg=float(np.median(end)),coverage=coverage)


def response(request):
    # Posture-only comparison may use different sampling rates. It cannot certify sliding.
    a,b=[np.asarray(request[k],float) for k in ("reference_tilt_deg","simulated_tilt_deg")]
    need(np.isfinite(b).all(),"invalid simulation posture")
    r,s=posture(a),posture(b)
    out=dict(ref_posture=r,sim_posture=s,scope="posture_only")
    if r["state"]=="unknown":
        return dict(out,status="unknown",reason="ambiguous or incomplete posture")
    match=r["state"]==s["state"]
    if not match or r["state"]!="upright" or request["action"]=="posture":
        return dict(out,**verdict(response=match))
    # A slide requires translation, direction and slowing. Never score near-zero motion
    # as a successful slide. XY alone cannot certify an upright final pose.
    if "reference" not in request or "simulated" not in request:
        return dict(out,status="unknown",reason="slide requires XY")
    plane=assess(dict(action="push",reference=request["reference"],simulated=request["simulated"]))
    if plane["status"]=="unknown":return dict(out,status="unknown",reason=plane["reason"])
    return dict(plane,ref_posture=r,sim_posture=s,scope="slide_and_posture",
                checks=dict(plane["checks"],response=True))


def assess(request):
    kind=request["action"]
    if kind=="posture" or (kind=="push" and ("reference_tilt_deg" in request or "simulated_tilt_deg" in request)):
        need("reference_tilt_deg" in request and "simulated_tilt_deg" in request,"two tilt histories required")
        return response(request)
    if kind=="impact":
        y=np.array(request["trace"],float)
        need(y.ndim==2 and y.shape[1]==4 and np.isfinite(y).all() and np.all(np.diff(y[:,0])>0)
             and request["mass_kg"]>0,"time, gap, velocity, force")
        return impact(*y.T,request["mass_kg"])
    if kind=="squeeze":
        y=np.asarray(request["strain"],float)
        on=np.asarray(request["loaded"])
        limit=request["minimum"]
        need(on.dtype==bool and y.ndim==on.ndim==1 and limit>0,"strain and boolean load flags")
        return recover(y,on,limit)
    need(kind in ("push","lift","shake"),"unknown action")
    a,b=[np.asarray(request[k],float) for k in ("reference","simulated")]
    need(a.shape==b.shape and len(a)>=8 and np.isfinite(b).all(),"equal clocks and finite simulation")
    need(a.ndim==1 if kind=="lift" else a.shape==(len(a),2),"dimensions")
    if kind=="shake":
        need(request["fps"]>0,"frame rate")
        return shake(a,b,request["fps"])
    if not np.isfinite(a).all():return dict(status="unknown",reason="missing reference")
    return lift(a,b) if kind=="lift" else push(a,b)


def run(request,dest):
    return save(dest,dict(criteria=POLICY,metrics=assess(read(request)),source=digest(__file__),input=digest(request)))
