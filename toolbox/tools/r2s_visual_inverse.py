"""Small inverse models for measured loads, vibration and articulated motion."""
import numpy as np
from scipy.optimize import least_squares, lsq_linear

from r2s_core.contracts import fields,need
from r2s_fragments import clocks, nint, number
from r2s_geometry_tools import vec
from r2s_physics_tools import evidence


def constitutive_work_fit(r):
    q=r.q
    fields(q,["train_design","train_external_work_j","holdout_design","holdout_external_work_j",
              "parameters","parameter_units","max_condition","evidence"],["nonnegative"])
    A=r.array(q["train_design"]).astype(float)
    H=r.array(q["holdout_design"]).astype(float)
    names=q["parameters"]
    units=q["parameter_units"]
    need(A.ndim==H.ndim==2 and 1<=A.shape[1]<=32 and H.shape[1]==A.shape[1] and
         A.shape[0]>=A.shape[1]+1 and len(H)>=1 and np.isfinite(A).all() and np.isfinite(H).all() and
         isinstance(names,list) and isinstance(units,list) and len(names)==len(units)==A.shape[1] and
         all(isinstance(x,str) and x.strip() for x in names+units) and len(set(names))==len(names),
         "need design matrices, unique parameter names and their units")
    y=vec(r,q["train_external_work_j"],(len(A),),"training work")
    h=vec(r,q["holdout_external_work_j"],(len(H),),"holdout work")
    need(A.shape!=H.shape or not(np.array_equal(A,H) and np.array_equal(y,h)),"holdout repeats training")
    m=q.get("nonnegative",[True]*A.shape[1])
    need(isinstance(m,list) and len(m)==A.shape[1] and all(type(v) is bool for v in m),"invalid constraint flags")
    s=np.linalg.norm(A,axis=0)
    need((s>0).all() and np.isfinite(s).all(),"degenerate column scales")
    condition=np.linalg.cond(A/s)
    limit=number(q["max_condition"],1,1e8,"condition limit")
    need(condition<=limit,"virtual-work system is rank-deficient or weakly excited")
    opt=lsq_linear(A/s,y,bounds=(np.where(m,0,-np.inf),np.inf))
    need(opt.success,"bounded constitutive fit failed")
    x=opt.x/s
    pred=H@x
    return dict(status="candidate",values=dict(zip(names,x)),units=dict(zip(names,units)),
                scaled_condition=condition,train_rms_j=np.sqrt(np.mean((A@x-y)**2)),
                holdout_rms_j=np.sqrt(np.mean((pred-h)**2)),evidence=evidence(q),
                scope="caller assembled virtual-work equations, measured loads and independent held-out trials"),{
                   "holdout_predicted_work_j.npy":pred}


def modal_frequency_response(r):
    from scipy.signal import find_peaks
    q=r.q
    fields(q,["time_s","channels","signal_units","band_hz"],["min_peak_ratio","max_modes"])
    t=clocks(r,q["time_s"],64)
    x=r.array(q["channels"]).astype(float)
    need(x.ndim==2 and x.shape[0]==len(t) and 2<=x.shape[1]<=16 and np.isfinite(x).all(),
         "need N x C simultaneous dense scalar channels")
    units=q["signal_units"]
    need(isinstance(units,str) and units.strip(),"supply one shared displacement unit")
    dt=np.diff(t).mean()
    need(np.allclose(np.diff(t),dt,rtol=1e-3,atol=1e-10),"resample to uniform acquisition time")
    bounds=q["band_hz"]
    need(isinstance(bounds,list) and len(bounds)==2,"supply [low, high] frequency")
    fs=1/dt
    a=number(bounds[0],0,fs/2,"low frequency")
    b=min(fs/2,number(bounds[1],a,fs/2*(1+1e-9),"high frequency"))
    width=2**int(np.floor(np.log2(min(1024,len(t)//4))))
    need(width>=16,"record too short")
    nfft=nint(q.get("max_modes",6),1,30,"maximum modes")
    prom=number(q.get("min_peak_ratio",.1),.001,1,"peak fraction")
    blocks=np.array([x[i:i+width,:] for i in range(0,len(t)-width+1,width//2)])
    win=np.hanning(width)
    blocks=(blocks-blocks.mean(axis=1,keepdims=True))*win[None,:,None]
    Z=np.fft.rfft(blocks,axis=1)
    S=np.einsum("bki,bkj->kij",Z,Z.conj())*2/(len(Z)*fs*np.sum(win**2))
    S[[0,-1]]*=.5
    eig,U=np.linalg.eigh(S)
    f=np.fft.rfftfreq(width,dt)
    power=eig[:,-1]
    good=(f>=a)&(f<=b)&(f>0)
    top=power[good].max(initial=0.)
    peaks=[]
    modes=[]
    if top>0:
        p=find_peaks(power,prominence=prom*top)[0]
        p=p[good[p]]
        p=p[np.argsort(-power[p])][:nfft]
        for k in p:
            v=U[k,:,-1]
            i=np.argmax(abs(v))
            v=v/v[i]
            modes.append(np.stack([v.real,v.imag],axis=1))
            peaks.append(dict(frequency_hz=f[k], spectral_energy=power[k],
                              first_to_second_ratio=power[k]/eig[k,-2] if eig[k,-2]>power[k]*1e-12 else None))
    return dict(modes=peaks,resolution_hz=fs/width,segment_count=len(Z),input_unit=units,
                scope="frequency domain decomposition; candidate output-only modes, no absolute stiffness/mass"),{
        "frequency_hz.npy":f,"leading_spectral_density.npy":power,
        "modes_real_imag.npy":np.asarray(modes).reshape(-1,x.shape[1],2)}


def beam_modulus(r):
    q=r.q
    fields(q,["length_m","linear_density_kg_m","second_moment_m4","boundary","mode_index","frequency_hz","evidence"])
    L=number(q["length_m"],.0001,100,"beam length")
    mass=number(q["linear_density_kg_m"],1e-8,1e6,"linear mass")
    inertia=number(q["second_moment_m4"],1e-20,1e4,"second area moment")
    n=nint(q["mode_index"],1,4,"mode index")
    frequency=number(q["frequency_hz"],1e-4,1e7,"natural frequency")
    roots={"cantilever":[1.875104068711961,4.694091132974175,7.854757438237613,10.99554073487547],
           "simply_supported":np.pi*np.arange(1,5)}
    key=q["boundary"]
    need(isinstance(key,str) and key in roots,"known cantilever or simply_supported boundary required")
    beta=roots[key][n-1]
    value=(2*np.pi*frequency*L*L/(beta*beta))**2*mass/inertia
    return dict(status="candidate",young_pa=value,bending_rigidity_nm2=value*inertia,
                evidence=evidence(q),scope="uniform slender Euler–Bernoulli beam, known mode index and boundary"),{}


def relaxation_fit(r):
    q=r.q
    fields(q,["train","holdout","time_constant_bounds_s","evidence"])
    bounds=vec(r,q["time_constant_bounds_s"],(2,),"time constant bounds")
    need(.00001<=bounds[0]<bounds[1]<=100000,"invalid time constant bounds")
    def read_trace(job):
        fields(job,["time_s","force_n","amplitude_scale"])
        t=clocks(r,job["time_s"],8)
        a=number(job["amplitude_scale"],1e-6,100,"known linear loading amplitude scale")
        y=vec(r,job["force_n"],t.shape,"measured force")
        need(len(t)<=100000 and abs(t[0])<1e-9 and (y>=0).all(),"force trace must start at hold time zero")
        return t,y,a
    x,y,a=read_trace(q["train"])
    h,z,b=read_trace(q["holdout"])
    need(x.shape!=h.shape or not(np.array_equal(x,h) and np.array_equal(y,z) and a==b),"holdout repeats training")
    amp=(y/a).max()
    need(amp>0 and np.ptp(y)>.02*y.max(),"insufficient measurable relaxation")
    u=y/amp/a
    def fun(p,t): return p[0]+p[1]*np.exp(-t/np.exp(p[2]))
    lo,hi=np.log(bounds)
    start=[max(0,u[-1]),max(.01,u[0]-u[-1]),float(np.clip(np.log(x[-1]/3),lo,hi))]
    res=least_squares(lambda p:fun(p,x)-u,start,bounds=([0,0,lo],[np.inf,np.inf,hi]))
    need(res.success and np.linalg.cond(res.jac)<1e5 and res.active_mask[2]==0,
         "relaxation time not independently supported by these samples")
    tau=np.exp(res.x[2])
    need(x[-1]>=.8*tau and x[1]<=tau,"training does not resolve the fitted timescale")
    pred=fun(res.x,h)*b*amp
    return dict(status="candidate",relaxed_force_n=res.x[0]*amp,transient_force_n=res.x[1]*amp,
                relaxation_time_s=tau,holdout_rmse_n=np.sqrt(np.mean((pred-z)**2)),evidence=evidence(q),
                scope="single exponential force relaxation under independently verified fixed deformation"),{
                   "holdout_force_n.npy":pred}


def pendulum_gravity_fit(r):
    q=r.q
    fields(q,["time_s","angle_rad","angular_speed_rad_s","angular_accel_rad_s2","evidence"],["known_length_m","holdout"])
    def prep(job):
        t=clocks(r,job["time_s"],12)
        angle,vel,acc=(vec(r,job[k],t.shape,k) for k in ("angle_rad","angular_speed_rad_s","angular_accel_rad_s2"))
        need(np.max(abs(angle))<=2.5,"angle is measured from stable hanging equilibrium")
        return np.c_[np.sin(angle),vel],-acc
    X,y=prep(q)
    scale=np.linalg.norm(X,axis=0)
    need((scale>0).all() and np.linalg.cond(X/scale)<1e3,"pendulum signals have insufficient excitation")
    fit=lsq_linear(X/scale,y,bounds=(0,np.inf))
    a,b=fit.x/scale
    need(fit.success and a>1e-6,"invalid fit")
    out=dict(status="candidate",gravity_over_length_s2=a,linear_drag_s=b,
             train_rmse_rad_s2=np.sqrt(np.mean((X@[a,b]-y)**2)),evidence=evidence(q),
             scope="point-mass pendulum and linear damping; gravity and length are confounded without separate length")
    if "known_length_m" in q:
        out["gravity_m_s2"]=a*number(q["known_length_m"],.001,100,"pendulum length")
    if "holdout" in q:
        fields(q["holdout"],["time_s","angle_rad","angular_speed_rad_s","angular_accel_rad_s2"])
        H,z=prep(q["holdout"])
        need(H.shape!=X.shape or not(np.array_equal(X,H) and np.array_equal(z,y)),"holdout repeats training")
        out["holdout_rmse_rad_s2"]=np.sqrt(np.mean((H@[a,b]-z)**2))
    return out,{}
