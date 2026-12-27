"""Local geometry and observation algorithms. All point coordinates are metric unless marked px."""
import numpy as np

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, nint, number, xyz


def vec(r, x, shape, name):
    a = r.array(x).astype(float)
    need(a.shape == shape and np.isfinite(a).all(), f"invalid {name}; expected {shape}")
    return a


def rigid(r, x):
    T = vec(r, x, (4,4), "rigid pose")
    R = T[:3,:3]
    need(np.allclose(T[3],[0,0,0,1],rtol=0,atol=1e-9) and
         np.allclose(R.T @ R,np.eye(3),rtol=0,atol=1e-6) and abs(np.linalg.det(R)-1)<1e-6,
         "expected a proper rigid pose")
    return T


def transform_points(r):
    q=r.q
    fields(q,["points_m","transforms"],["inverse"])
    p=xyz(r,q["points_m"])
    Ts=q["transforms"]
    inv=q.get("inverse",False)
    need(type(inv) is bool and isinstance(Ts,list) and 1<=len(Ts)<=32,
         "need 1–32 transforms in application order and a boolean inverse")
    T=np.eye(4)
    for x in Ts:
        T=rigid(r,x)@T
    if inv:
        T=np.linalg.inv(T)
    return dict(transform=T, count=len(p)),{"points_m.npy":p@T[:3,:3].T+T[:3,3]}


def triangulate_points(r):
    q=r.q
    fields(q,["projection","pixels_uv","valid","max_error_px"],["min_angle_deg"])
    pixels=r.array(q["pixels_uv"]).astype(float)
    need(pixels.ndim==3 and pixels.shape[-1]==2 and 2<=pixels.shape[0]<=32 and
         1<=pixels.shape[1]<=10000,"pixels must be V x N x 2")
    C,N=pixels.shape[:2]
    P=vec(r,q["projection"],(C,3,4),"metric projection matrices")
    mask=r.array(q["valid"])
    need(mask.shape==(C,N) and np.isin(mask,[0,1]).all(),"invalid visibility mask")
    mask=mask.astype(bool)
    need(np.isfinite(pixels[mask]).all(),"observed pixels must be finite")
    need(all(np.linalg.det(p[:,:3])>0 and np.linalg.cond(p[:,:3])<1e8 for p in P),
         "each P must be K[R|t] with positive orientation and well-conditioned left block")
    centers=np.array([-np.linalg.solve(p[:,:3],p[:,3]) for p in P])
    err_limit=number(q["max_error_px"],1e-6,1000,"pixel error threshold")
    angle=number(q.get("min_angle_deg",1),.01,90,"minimum triangulation angle")
    X=np.full((N,3),np.nan)
    E=np.full(N,np.nan)
    for i in range(N):
        keep=mask[:,i]
        if keep.sum()<2:
            continue
        p=P[keep]
        u,v=pixels[keep,i].T
        A=np.stack([u[:,None]*p[:,2]-p[:,0],v[:,None]*p[:,2]-p[:,1]],axis=1).reshape(-1,4)
        A/=np.maximum(np.linalg.norm(A[:,:3],axis=1,keepdims=True),1e-20)
        _,s,Vt=np.linalg.svd(A,full_matrices=False)
        h=Vt[-1]
        if abs(h[3])<1e-12 or s[-2]<s[0]*1e-10:
            continue
        Y=h/h[3]
        z=p@Y
        if np.any(z[:,2]<=0):
            continue
        rays=Y[:3]-centers[keep]
        lengths=np.linalg.norm(rays,axis=1)
        if np.any(lengths<=1e-12):
            continue
        rays/=lengths[:,None]
        if np.min(abs(rays@rays.T))>np.cos(np.deg2rad(angle)):
            continue
        error=np.linalg.norm(z[:,:2]/z[:,2:]-pixels[keep,i],axis=1)
        E[i]=np.sqrt(np.mean(error**2))
        if error.max()<=err_limit:
            X[i]=Y[:3]
    good=np.isfinite(X[:,0])
    return dict(count=N, valid_count=int(good.sum()), max_error_px=err_limit), {
        "points_m.npy":X,"valid.npy":good,"reprojection_rmse_px.npy":E}


def register_points(r):
    q=r.q
    fields(q,["source_m","target_m"],["weights","fit_scale"])
    a,b=xyz(r,q["source_m"],100000),xyz(r,q["target_m"],100000)
    need(a.shape==b.shape and len(a)>=3,"need at least three matched point pairs")
    w=vec(r,q["weights"],(len(a),),"weights") if "weights" in q else np.ones(len(a))
    fit=q.get("fit_scale",False)
    need(type(fit) is bool and (w>=0).all() and np.isfinite(w.sum()) and w.sum()>0,"invalid fit options")
    w=w/w.sum()
    ac=w@a
    bc=w@b
    aa,bb=a-ac,b-bc
    U,S,Vt=np.linalg.svd(aa.T@(w[:,None]*bb))
    need(S[0]>0 and S[1]>S[0]*1e-8,"point correspondence geometry is degenerate")
    sign=np.sign(np.linalg.det(Vt.T@U.T))
    d=np.array([1.,1.,sign])
    R=(Vt.T*d)@U.T
    scale=(d@S)/(w@(aa**2).sum(1)) if fit else 1.
    need(scale>0,"invalid estimated scale")
    t=bc-scale*(R@ac)
    points=scale*(a@R.T)+t
    err=np.linalg.norm(points-b,axis=1)
    return dict(scale=scale, rotation=R, translation_m=t, weighted_rmse_m=np.sqrt(w@(err**2))),{
        "registered_m.npy":points,"residual_m.npy":err}


def fit_support_plane(r):
    q=r.q
    fields(q,["points_m","up_direction","distance_threshold_m"],["trials","min_support_fraction"])
    p=xyz(r,q["points_m"],100000)
    up=vec(r,q["up_direction"],(3,),"up direction")
    need(len(p)>=3 and np.linalg.norm(up)>1e-8,"insufficient points or up direction")
    up/=np.linalg.norm(up)
    dist=number(q["distance_threshold_m"],1e-7,1.,"distance threshold")
    trials=nint(q.get("trials",100),10,300,"RANSAC trials")
    frac=number(q.get("min_support_fraction",.3),.01,1,"support fraction")
    rng=np.random.default_rng(0)
    best=None
    for _ in range(trials):
        a,b,c=p[rng.choice(len(p),3,False)]
        n=np.cross(b-a,c-a)
        ln=np.linalg.norm(n)
        if ln<=1e-12 or abs(n@up)/ln < .5:
            continue
        m=np.abs(p@(n/ln)-a@(n/ln))<=dist
        if best is None or m.sum()>best.sum():
            best=m
    need(best is not None and best.sum()>=max(3,frac*len(p)),"insufficient support for an up-facing plane")
    center=p[best].mean(0)
    _,s,Vt=np.linalg.svd(p[best]-center,full_matrices=False)
    need(s[1]>s[0]*1e-8,"plane support is collinear")
    n=Vt[-1]
    n*=1 if n@up>=0 else -1
    need(n@up>=.5,"refined plane disagrees with up direction")
    d=-center@n
    y=p@n+d
    m=np.abs(y)<=dist
    need(m.sum()>=max(3,frac*len(p)),"refined plane has insufficient support")
    return dict(normal=n, offset_m=d, support_count=int(m.sum()), rms_m=np.sqrt(np.mean(y[m]**2))), {
        "inlier.npy":m,"signed_distance_m.npy":y}


def track_video_points(r):
    import cv2
    from pathlib import Path
    q=r.q
    fields(q,["video","points_uv","max_frames"],["fb_threshold_px","window_px"])
    p=(r.path.parent/q["video"]).resolve()
    need(p.is_file() and p.stat().st_size<=1_000_000_000,"missing or oversized local video")
    r.add(p)
    a=r.array(q["points_uv"]).astype(np.float32)
    need(a.ndim==2 and a.shape[1]==2 and 1<=len(a)<=512 and np.isfinite(a).all(),"expected N x 2 starting pixels")
    n=nint(q["max_frames"],2,1800,"frame limit")
    w=nint(q.get("window_px",21),5,81,"window size")
    need(w%2==1,"window must be odd")
    threshold=number(q.get("fb_threshold_px",1.),.05,20,"backtracking error threshold")
    cap=cv2.VideoCapture(str(p))
    result=np.full((n,len(a),2),np.nan)
    try:
        ok,img=cap.read()
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        need(ok and 1<=fps<=1000 and img.shape[0]*img.shape[1]<=9_000_000,"unsupported or undecodable video")
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        h,b=gray.shape
        need((a[:,0]>=0).all() and (a[:,0]<b).all() and (a[:,1]>=0).all() and (a[:,1]<h).all(),
             "starting pixels outside the decoded frame")
        result[0]=a
        idx=np.arange(len(a))
        count=1
        for i in range(1,n):
            ok,img=cap.read()
            if not ok: break
            curr=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            need(curr.shape==gray.shape,"video frame size changed")
            if len(idx):
                args=dict(winSize=(w,w),maxLevel=3)
                f,st,_=cv2.calcOpticalFlowPyrLK(gray,curr,a[:,None,:],None,**args)
                keep=st[:,0].astype(bool)&np.isfinite(f[:,0,:]).all(1)
                idx,a,f=idx[keep],a[keep],f[keep]
                if len(idx):
                    back,st,_=cv2.calcOpticalFlowPyrLK(curr,gray,f,None,**args)
                    f=f[:,0]
                    valid=(st[:,0].astype(bool)&(np.linalg.norm(back[:,0,:]-a,axis=1)<=threshold)&
                           (f[:,0]>=0)&(f[:,0]<b)&(f[:,1]>=0)&(f[:,1]<h))
                    idx,a=idx[valid],f[valid]
                    result[i,idx]=a
            gray=curr
            count=i+1
        need(count>=2,"need two decoded frames")
    finally:
        cap.release()
    y=result[:count]
    return dict(frames=count, nominal_fps=fps, tracked_final=int(np.isfinite(y[-1,:,0]).sum()),
                clock="nominal frame-index clock; caller must verify constant FPS before physical use"), {
        "pixels_uv.npy":y,"valid.npy":np.isfinite(y[:,:,0]),"time_s.npy":np.arange(count)/fps}


def contact_intervals(r):
    q=r.q
    fields(q,["time_s","force_n","on_n","off_n","max_gap_s"],["min_samples"])
    t=clocks(r,q["time_s"])
    raw=r.array(q["force_n"]).astype(float)
    need(raw.shape==t.shape and not np.isinf(raw).any(),"expected one normal force per timestamp")
    hi=number(q["on_n"],1e-9,1e6,"contact onset force")
    lo=number(q["off_n"],0,hi,"contact release force")
    gap=number(q["max_gap_s"],1e-7,100,"maximum contact time gap")
    n=nint(q.get("min_samples",2),1,len(t),"minimum samples")
    intervals=[]
    m=np.zeros(len(t),dtype=bool)
    start=None
    def finish(i):
        if start is not None and i-start>=n:
            m[start:i]=True
            intervals.append([int(start),int(i-1),float(t[start]),float(t[i-1])])
    for i,x in enumerate(raw):
        if (i and t[i]-t[i-1]>gap) or not np.isfinite(x) or x<=lo:
            finish(i)
            start=None
        if start is None and np.isfinite(x) and x>=hi and x>lo:
            start=i
    finish(len(t))
    return dict(intervals=intervals, format=["start_index","end_index_inclusive","first_time_s","last_time_s"]), {
        "contact.npy":m,"observed.npy":np.isfinite(raw)}


def score_curve(r):
    q=r.q
    fields(q,["time_s","reference","prediction","channels"])
    t=clocks(r,q["time_s"])
    a,b=(r.array(q[k]).astype(float) for k in ("reference","prediction"))
    names=q["channels"]
    need(a.shape==b.shape and a.ndim==2 and a.shape[0]==len(t) and
         isinstance(names,list) and 1<=len(names)==a.shape[1]<=32 and
         all(isinstance(v,str) and v.strip() for v in names) and len(set(names))==len(names) and
         not np.isinf(a).any() and not np.isinf(b).any(),"expected aligned N x C arrays and unique channel names with units")
    res={}
    for i,n in enumerate(names):
        good=np.isfinite(a[:,i])&np.isfinite(b[:,i])
        d=b[good,i]-a[good,i]
        res[n]=dict(count=len(d),coverage=len(d)/len(t),rmse=np.sqrt(np.mean(d**2)) if len(d) else None,
                    mae=np.mean(abs(d)) if len(d) else None,terminal_error=b[-1,i]-a[-1,i] if good[-1] else None)
    return dict(channels=res, scope="pointwise; units are those of each supplied channel"),{}
