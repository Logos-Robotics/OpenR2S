"""Reusable local algorithms. Inputs use SI and caller-supplied data, not demo IDs."""
from hashlib import file_digest
from pathlib import Path

import numpy as np

from r2s_core.contracts import encode, fields, need, read, save, seal, verify


def file_hash(path):
    with Path(path).open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


class Input:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.files = {}
        need(self.path.stat().st_size <= 50_000_000, "request too large; use NPY")
        self.add(self.path)
        self.q = read(self.path)

    def add(self, path):
        path = path.resolve()
        h = file_hash(path)
        need(self.files.setdefault(str(path), h) == h, "input changed during calculation")
        return path

    def array(self, value):
        if isinstance(value, dict):
            fields(value, ["npy"])
            p = (self.path.parent / value["npy"]).resolve()
            need(p.suffix == ".npy" and p.stat().st_size <= 96_000_000, "expected a bounded NPY input")
            self.add(p)
            a = np.load(p, allow_pickle=False)
        else:
            a = np.asarray(value)
        need(a.size <= 12_000_000 and a.dtype.kind in "bifu", "expected a bounded numeric array")
        return a

    def check(self):
        need(all(file_hash(Path(p)) == h for p,h in self.files.items()), "input changed during calculation")


def xyz(r, value, nmax=500_000):
    a = r.array(value).astype(float)
    need(a.ndim == 2 and a.shape[1] == 3 and 0 < len(a) <= nmax and np.isfinite(a).all(),
         "expected finite N×3 SI coordinates")
    return a


def number(x, lo, hi, name):
    need(type(x) in (int,float) and np.isfinite(x) and lo <= x <= hi, f"invalid {name}")
    return float(x)


def nint(x, lo, hi, name):
    need(type(x) is int and lo <= x <= hi, f"invalid {name}")
    return x


def clocks(r, val, least=2):
    t = r.array(val).astype(float)
    need(t.ndim == 1 and least <= len(t) <= 500_000 and np.isfinite(t).all()
         and np.all(np.diff(t)>0), "need finite strictly increasing timestamps in seconds")
    return t


def backproject_depth(r):
    q = r.q
    fields(q, ["depth","fx","fy","cx","cy","to_m"], ["mask","max_depth_m","stride","world_from_camera"])
    a = r.array(q["depth"]).astype(float) * number(q["to_m"], 1e-9, 100, "depth scale")
    need(a.ndim == 2 and a.size > 0, "depth must be an H×W array")
    fx,fy = (number(q[k], 1e-6, 1e7, k) for k in ("fx","fy"))
    cx,cy = (number(q[k], -1e7, 1e7, k) for k in ("cx","cy"))
    stride = nint(q.get("stride",1),1,256,"stride")
    v,u = np.mgrid[0:a.shape[0]:stride,0:a.shape[1]:stride]
    z=a[v,u]
    keep=np.isfinite(z)&(z>0)&(z<=number(q.get("max_depth_m",100),1e-6,1000,"max depth"))
    if "mask" in q:
        m=r.array(q["mask"])
        need(m.shape==a.shape and np.isin(m,[0,1]).all(), "expected binary mask with depth dimensions")
        keep &= m[v,u]!=0
    u,v,z=u[keep],v[keep],z[keep]
    need(0 < len(u) <= 500_000, "no valid depth points or too many; set stride")
    pts=np.stack([(u-cx)*z/fx,(v-cy)*z/fy,z],axis=1)
    frame="camera x right, y down, z forward"
    if "world_from_camera" in q:
        x=r.array(q["world_from_camera"]).astype(float)
        need(x.shape==(4,4) and np.isfinite(x).all() and np.allclose(x[3],[0,0,0,1]),
             "expected rigid homogeneous transform")
        R=x[:3,:3]
        need(np.allclose(R.T@R,np.eye(3),atol=1e-6,rtol=0) and abs(np.linalg.det(R)-1)<1e-6,
             "transform must be rigid with proper rotation")
        pts=pts@R.T+x[:3,3]
        frame="world from supplied transform"
    return dict(count=len(pts), frame=frame, units="meters; pixel indices ordered u,v"), {
        "points_m.npy":pts, "pixels_uv.npy":np.c_[u,v]}


def cloud_distance(r):
    from scipy.spatial import cKDTree
    q=r.q
    fields(q,["reference_m","estimate_m"],["threshold_m"])
    a,b=xyz(r,q["reference_m"]),xyz(r,q["estimate_m"])
    d1=cKDTree(b).query(a)[0]
    d2=cKDTree(a).query(b)[0]
    stats=lambda d:dict(mean_m=d.mean(), rms_m=np.sqrt(np.mean(d*d)), p95_m=np.percentile(d,95), max_m=d.max())
    o=dict(chamfer_mean_m=(d1.mean()+d2.mean())/2, reference_to_estimate=stats(d1),
           estimate_to_reference=stats(d2), count=[len(a),len(b)], alignment="caller-supplied common frame")
    if "threshold_m" in q:
        t=number(q["threshold_m"],1e-9,10,"threshold")
        p,rr=float((d2<=t).mean()),float((d1<=t).mean())
        o.update(threshold_m=t,precision=p,recall=rr,f1=2*p*rr/(p+rr) if p+rr else 0.)
    return o,{}


def mask_suppress(r):
    q=r.q
    fields(q,["masks","scores"],["iou_threshold","min_score"])
    m=r.array(q["masks"])
    need(m.ndim==3 and 1<=len(m)<=128 and np.isin(m,[0,1]).all(), "expected up to 128 binary N×H×W masks")
    m=m.astype(bool)
    s=r.array(q["scores"]).astype(float)
    need(s.shape==(len(m),) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all(), "expected one score 0–1 per mask")
    it=number(q.get("iou_threshold",.7),0,1,"IoU threshold")
    ms=number(q.get("min_score",.1),0,1,"score threshold")
    area=m.sum(axis=(1,2))
    keep, reasons=[],{}
    for i in np.argsort(-s,kind="stable"):
        if area[i]==0: reasons[str(i)]="empty"
        elif s[i]<ms: reasons[str(i)]="below confidence"
        else:
            for j in keep:
                common=np.count_nonzero(m[i]&m[j])
                if common/(area[i]+area[j]-common)>it:
                    reasons[str(i)]="overlaps kept mask "+str(j)
                    break
            else: keep.append(int(i))
    return dict(indices=keep, dropped=reasons, iou_threshold=it, min_score=ms), {
        "masks_kept.npy":m[keep]}


def property_knn(r):
    from scipy.spatial import cKDTree
    q=r.q
    fields(q,["source_m","source_values","query_m","channels","max_radius_m"],["k"])
    a,b=xyz(r,q["source_m"]),xyz(r,q["query_m"])
    f=r.array(q["source_values"]).astype(float)
    names=q["channels"]
    need(isinstance(names,list) and names and all(isinstance(i,str) and i.strip() for i in names)
         and len(set(names))==len(names), "channels must name their quantities and units")
    need(f.shape==(len(a),len(names)) and np.isfinite(f).all(), "expected finite source vectors")
    k=nint(q.get("k",1),1,min(32,len(a)),"k")
    need(len(b)*len(names)*k<=12_000_000, "reduce channels, k or query size")
    radius=number(q["max_radius_m"],1e-9,10,"maximum radius")
    d,j=cKDTree(a).query(b,k=np.arange(1,k+1))
    valid=d[:,-1]<=radius
    ans=np.full((len(b),len(names)),np.nan)
    ans[valid]=f[j[valid]].mean(axis=1)
    return dict(channels=names, support_count=int(valid.sum()), query_count=len(b), k=k, max_radius_m=radius,
                unknown="NaN rows where the kth neighbor is outside the support radius",
                scope="numerical interpolation, no material classification"), {
                    "values.npy":ans,"valid.npy":valid,"neighbor_radius_m.npy":d[:,-1]}


def mass_integrate(r):
    q=r.q
    fields(q,["centers_m","sizes_m","density_kg_m3","disjoint_cells","evidence"])
    need(q["disjoint_cells"] is True and isinstance(q["evidence"],str) and q["evidence"].strip(),
         "declare disjoint cells, occupancy and density evidence")
    p=xyz(r,q["centers_m"])
    s=xyz(r,q["sizes_m"])
    d=r.array(q["density_kg_m3"]).astype(float)
    need(p.shape==s.shape and d.shape==(len(p),) and (s>0).all() and np.isfinite(d).all()
         and (d>=0).all() and np.max(abs(p))<1e4 and np.max(s)<1e3 and np.max(d)<=1e6, "invalid cells or density")
    need(len(np.unique(p,axis=0))==len(p), "duplicate centers")
    v=s.prod(1)
    m=v*d
    mass=m.sum()
    need(mass>0 and np.isfinite(mass), "no positive mass")
    com=(m[:,None]*p).sum(0)/mass
    c=p-com
    v2=np.einsum("ij,ij->i",c,c)
    j=np.diag((m[:,None]*(s*s).sum(axis=1)[:,None] - m[:,None]*s*s).sum(0)/12)
    j+=np.eye(3)*np.sum(m*v2)-c.T@(m[:,None]*c)
    need(np.isfinite(j).all() and np.min(np.linalg.eigvalsh(j))>0,"invalid integrated inertia")
    return dict(mass_kg=mass, center_of_mass_m=com, inertia_about_com_kg_m2=j,
                cell_volume_m3=v.sum(), count=len(p), evidence=q["evidence"], kind="candidate",
                scope="uniform density per axis-aligned disjoint cell; overlap beyond duplicate centers not tested"), {}


def align_times(r):
    q=r.q
    fields(q,["target_s","streams","max_gap_s"])
    grid=clocks(r,q["target_s"])
    gap=number(q["max_gap_s"],1e-9,100,"max gap")
    streams=q["streams"]
    need(isinstance(streams,dict) and 1<=len(streams)<=16,"expected named streams")
    data,report={},{}
    budget=0
    for i,(name,s) in enumerate(streams.items()):
        fields(s,["time_s","values","offset_s"])
        t=clocks(r,s["time_s"])+number(s["offset_s"],-1e6,1e6,"clock offset")
        a=r.array(s["values"]).astype(float)
        if a.ndim==1: a=a[:,None]
        need(a.ndim==2 and a.shape[0]==len(t) and 1<=a.shape[1]<=64 and np.isfinite(a).all(),
             "invalid linear time series")
        need((np.diff(t)>0).all(), "offset exceeds timestamp resolution")
        budget += len(grid)*a.shape[1]
        need(budget<=12_000_000, "reduce combined resampling output size")
        idx=np.searchsorted(t,grid)
        nearest=np.clip(idx,0,len(t)-1)
        tol=min(1e-9,gap/100)
        former=np.clip(idx-1,0,len(t)-1)
        nearest=np.where(abs(t[former]-grid)<abs(t[nearest]-grid),former,nearest)
        exact=abs(t[nearest]-grid)<=tol
        after=np.clip(idx,0,len(t)-1)
        valid=exact|((idx>0)&(idx<len(t))&((t[after]-t[former])<=gap+tol))
        a2=np.stack([np.interp(grid,t,x) for x in a.T],axis=1)
        a2[exact]=a[nearest[exact]]
        a2[~valid]=np.nan
        value,mask=f"stream_{i}.npy",f"valid_{i}.npy"
        data[value],data[mask]=a2,valid
        report[name]=dict(values=value,valid_mask=mask, valid_count=int(valid.sum()),sample_count=len(grid))
    data["time_s.npy"]=grid
    return dict(streams=report,scope="explicit clock offset; no extrapolation, gap bridging or rotational interpolation"), data


def free_slide_friction(r):
    q=r.q
    fields(q,["time_s","xy_m","unforced_level_translation","evidence"])
    need(q["unforced_level_translation"] is True and isinstance(q["evidence"],str) and q["evidence"].strip(),
         "requires an identified, unforced, level, straight sliding interval")
    t=clocks(r,q["time_s"],9)
    a=r.array(q["xy_m"]).astype(float)
    need(a.shape==(len(t),2) and np.isfinite(a).all(),"expected finite N×2 XY trajectory")
    elapsed=t-t[0]
    T=elapsed[-1]
    x=elapsed/T
    direction=a[-1]-a[0]
    length=np.linalg.norm(direction)
    need(T>=.05 and length>=.005,"insufficient sliding time or motion")
    direction=direction/length
    z=a-a[0]
    y=z@direction
    cross=z@np.array([-direction[1],direction[0]])
    A=np.c_[np.ones(len(x)), x, .5*x*x]
    coeff=np.linalg.lstsq(A,y,rcond=None)[0]
    for _ in range(7):
        res=y-A@coeff
        sig=max(1e-8,1.4826*np.median(np.abs(res-np.median(res))))
        w=np.sqrt(np.minimum(1.,1.5*sig/np.maximum(abs(res),1e-20)))
        coeff=np.linalg.lstsq(w[:,None]*A,w*y,rcond=None)[0]
    rmse=float(np.sqrt(np.mean((y-A@coeff)**2)))
    lateral=float(np.sqrt(np.mean(cross**2)))
    decel=-coeff[2]/T**2
    v0=coeff[1]/T
    vend=v0-decel*T
    g=9.80665
    reasons=[]
    if not 1e-6<decel/g<=2: reasons.append("no supported Coulomb deceleration")
    if v0<=0 or vend<-.02*v0: reasons.append("trace includes stopping, reversing or continued drive")
    if lateral>max(.001,.06*length): reasons.append("lateral motion too large")
    if rmse>max(.001,.04*length): reasons.append("trajectory incompatible with constant deceleration")
    return dict(status="reject" if reasons else "candidate", friction=None if reasons else decel/g, issues=reasons,
                deceleration_m_s2=decel, first_speed_m_s=v0,last_speed_m_s=vend,rmse_m=rmse,lateral_rms_m=lateral,
                direction_xy=direction,evidence=q["evidence"],
                scope="Coulomb kinetic friction proxy; no mass, static friction or active force estimate"), {}


def signal_peaks(r):
    from scipy.signal import detrend, find_peaks, periodogram
    q=r.q
    fields(q,["time_s","signal","signal_unit"],["band_hz","min_prominence_ratio","max_peaks"])
    t=clocks(r,q["time_s"],32)
    dt=np.diff(t).mean()
    need(np.allclose(np.diff(t),dt,rtol=1e-3,atol=1e-10),"resample or provide uniformly sampled signal")
    y=r.array(q["signal"]).astype(float)
    name=q["signal_unit"]
    need(y.shape==t.shape and np.isfinite(y).all() and isinstance(name,str) and name.strip(),
         "expected finite scalar time series with units")
    nyquist=.5/dt
    band=q.get("band_hz",[0.,nyquist])
    need(isinstance(band,list) and len(band)==2,"expected a [min,max] frequency band")
    lo=number(band[0],0,nyquist*(1+1e-10),"minimum frequency")
    hi=number(band[1],lo,nyquist*(1+1e-10),"maximum frequency")
    lo,hi=min(lo,nyquist),min(hi,nyquist)
    f,p=periodogram(detrend(y,type="linear"),fs=1/dt,window="hann",detrend=False)
    use=(f>=lo)&(f<=hi)&(f>0)
    top=float(p[use].max(initial=0))
    rel=number(q.get("min_prominence_ratio",.08),0,1,"relative prominence")
    n=nint(q.get("max_peaks",8),1,100,"peak count")
    peaks=[]
    if top>1e-24:
        idx,props=find_peaks(p,prominence=rel*top)
        sel=np.flatnonzero(use[idx])
        rank=sel[np.argsort(-p[idx[sel]],kind="stable")][:n]
        peaks=[dict(frequency_hz=f[idx[i]],power_density=p[idx[i]],prominence=props["prominences"][i]) for i in rank]
    return dict(peaks=peaks, resolution_hz=f[1], sample_rate_hz=1/dt, input_unit=name,
                scope="detrended Hann periodogram; spectral peaks alone do not identify material"), {
                    "frequency_hz.npy":f,"power_density.npy":p}


def spring_forces(r):
    q=r.q
    fields(q,["points_m","velocities_m_s","edges","rest_m","stiffness_n_m","damping_n_s_m"])
    p,v=xyz(r,q["points_m"]),xyz(r,q["velocities_m_s"])
    e=r.array(q["edges"])
    need(v.shape==p.shape and e.ndim==2 and e.shape[1]==2 and e.dtype.kind in "iu" and
         0<len(e)<=500_000 and (e>=0).all() and (e<len(p)).all() and (e[:,0]!=e[:,1]).all(),
         "invalid velocity or undirected edge array")
    need(len(np.unique(np.sort(e,axis=1),axis=0))==len(e),"duplicate spring edges")
    pp=[r.array(q[k]).astype(float) for k in ("rest_m","stiffness_n_m","damping_n_s_m")]
    need(all(a.shape==(len(e),) and np.isfinite(a).all() and (a>=0).all() for a in pp)
         and (pp[0]>0).all(),"need physical rest lengths and edge coefficients")
    rst,k,c=pp
    i,j=e.T
    delta=p[j]-p[i]
    L=np.linalg.norm(delta,axis=1)
    need((L>1e-10).all(),"coincident spring endpoints")
    n=delta/L[:,None]
    vel=np.einsum("ij,ij->i",v[j]-v[i],n)
    tension=k*(L-rst)+c*vel
    g=tension[:,None]*n
    force=np.zeros_like(p)
    np.add.at(force,i,g)
    np.add.at(force,j,-g)
    return dict(nodes=len(p),edges=len(e),elastic_energy_j=.5*np.sum(k*(L-rst)**2),
                dissipated_power_w=np.sum(c*vel*vel),force_sum_n=force.sum(0),
                scope="linear spring with axial damping; no time integration, contact or parameter learning"), {
                    "force_on_nodes_n.npy":force,"edge_tension_n.npy":tension}


def collision_diagnostic(r):
    q=r.q
    fields(q,["before_m_s","after_m_s","isolated_1d_pair","evidence"],["masses_kg"])
    need(q["isolated_1d_pair"] is True and isinstance(q["evidence"],str) and q["evidence"].strip(),
         "requires an isolated head-on two-body collision")
    a,b=(r.array(q[k]).astype(float) for k in ("before_m_s","after_m_s"))
    need(a.shape==b.shape==(2,) and np.isfinite(a).all() and np.isfinite(b).all() and a[0]>a[1],
         "velocities needed for the two approaching bodies, ordered from left to right")
    d=b-a
    coef=(b[1]-b[0])/(a[0]-a[1])
    ok=bool(d[0]<-1e-8 and d[1]>1e-8 and 0<=coef<=1)
    out=dict(status="candidate" if ok else "reject", restitution=coef if ok else None,
             mass_ratio_0_over_1=-d[1]/d[0] if ok else None,evidence=q["evidence"],
             scope="uses signed pre/post velocities; no collision time detection or video trajectory reconstruction")
    if "masses_kg" in q:
        m=r.array(q["masses_kg"]).astype(float)
        need(m.shape==(2,) and (m>0).all() and np.isfinite(m).all(),"expected positive masses")
        out.update(momentum_change_kg_m_s=m@d, kinetic_energy_change_j=.5*m@(b*b-a*a))
    return out,{}


def assemble_box_spec(r):
    q=r.q
    fields(q,["mass_result","mass_anchor","friction_result","friction_anchor","object_id","surface_id"])
    for k in ("object_id","surface_id"):
        need(isinstance(q[k],str) and q[k].strip(), "need object and surface IDs")
    inputs={}
    for k,op in (("mass","mass_integrate"),("friction","free_slide_friction")):
        p=(r.path.parent/q[k+"_result"]).resolve()
        r.add(p/"lock.json")
        need(verify(p,q[k+"_anchor"])["op"]==op,"wrong input tool artifact")
        r.add(p/"result.json")
        inputs[k]=read(p/"result.json")["value"]
        need(verify(p,q[k+"_anchor"])["op"]==op,"input artifact changed")
    m,f=inputs["mass"],inputs["friction"]
    need(m["kind"]=="candidate" and f["status"]=="candidate","input candidate rejected")
    number(m["mass_kg"], .001, 20, "box mass in kg")
    number(f["friction"], .01, 2, "box kinetic friction")
    o=dict(object_id=q["object_id"],surface_id=q["surface_id"],mass_kg=m["mass_kg"],friction=f["friction"],
           source=dict(mass_kg=dict(kind="candidate",evidence="mass_integrate:"+q["mass_anchor"]),
                       friction=dict(kind="candidate",evidence="free_slide_friction:"+q["friction_anchor"])))
    return dict(spec_file="box_spec.json",auto_writeback=False,
                scope="transfers candidate mass and friction only; box model retains its centered cuboid inertia"), {
                    "box_spec.json":o}


FUNCTIONS={f.__name__: f for f in (backproject_depth,cloud_distance,mask_suppress,property_knn,
                                    mass_integrate,align_times,free_slide_friction,signal_peaks,
                                    spring_forces,collision_diagnostic,assemble_box_spec)}


def build_op(name, handler=None, dependencies=None):
    if handler is None:
        handler=FUNCTIONS[name]
    def run(source, dest):
        r=Input(source)
        dst=Path(dest).resolve()
        value, data=handler(r)
        r.check()
        need(not any(Path(p).is_relative_to(dst) for p in r.files),"output must not contain inputs")
        info=dict(value=value, op=name, inputs=r.files, artifacts=sorted(data))
        encode(info)
        encode({k:a for k,a in data.items() if k.endswith(".json")})
        need(all(not np.isinf(a).any() for k,a in data.items() if k.endswith(".npy")), "infinite result")
        dst.mkdir(parents=True,exist_ok=False)
        for label,a in data.items():
            if label.endswith(".json"):
                save(dst/label,a)
            else:
                np.save(dst/label,a,allow_pickle=False)
        save(dst/"result.json",info)
        meta=dict(op=name, code=file_hash(__file__))
        if name not in FUNCTIONS:
            from sys import modules
            here=Path(__file__).resolve().parent
            sources=dependencies or ("r2s_expansion.py","r2s_geometry_tools.py","r2s_physics_tools.py",
                          "r2s_material_tools.py","r2s_workflow_tools.py")
            meta["code_dependencies"]={p:file_hash(here/p) for p in sources}
            meta["implementation_module"]=modules[handler.__module__].__name__
        anchor=seal(dst,meta)
        return dict(dest=dst, anchor=anchor, files={k:dst/k for k in list(data)+["result.json"]}, **value)
    return run
