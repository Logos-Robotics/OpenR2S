"""Calibrated image and displacement primitives for visual identification."""
import numpy as np

from r2s_core.contracts import fields, need
from r2s_fragments import nint, number, xyz
from r2s_geometry_tools import rigid, vec


def dic_patch_track(r):
    import cv2
    q=r.q
    fields(q,["reference_gray","deformed_gray","points_uv","patch_radius_px","search_radius_px"],
           ["min_zncc","min_peak_gap","min_texture"])
    im=[]
    for key in ("reference_gray","deformed_gray"):
        a=r.array(q[key]).astype(np.float32)
        need(a.ndim==2 and a.size and np.isfinite(a).all() and a.min()>=0 and a.max()<=1,
             "grayscale images must be normalized to [0,1]")
        im.append(a)
    a,b=im
    need(a.shape==b.shape,"images must share a pixel grid")
    p=r.array(q["points_uv"])
    need(p.ndim==2 and p.shape[1]==2 and p.dtype.kind in "iu" and 1<=len(p)<=3000,
         "use integer N x 2 seed pixels")
    k=nint(q["patch_radius_px"],3,40,"patch radius")
    s=nint(q["search_radius_px"],2,100,"search radius")
    need(len(p)*(2*(s+k)+1)**2<=35_000_000,"patch search budget exceeded")
    h=number(q.get("min_zncc",.8),0,1,"minimum correlation")
    gap=number(q.get("min_peak_gap",.04),0,1,"minimum peak separation")
    tex=number(q.get("min_texture",.025),.0001,.5,"minimum texture contrast")
    uv=np.full((len(p),2),np.nan)
    conf=np.full(len(p),np.nan)
    for i,(x,y) in enumerate(p):
        x,y=int(x),int(y)
        rad=s+k
        if x<rad or y<rad or x+rad>=a.shape[1] or y+rad>=a.shape[0]: continue
        patch=a[y-k:y+k+1,x-k:x+k+1]
        if patch.std()<tex: continue
        search=b[y-rad:y+rad+1,x-rad:x+rad+1]
        c=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
        row,col=np.unravel_index(np.argmax(c),c.shape)
        mid=float(c[row,col])
        conf[i]=mid
        if row in (0,2*s) or col in (0,2*s) or mid<h: continue
        c2=c.copy()
        c2[max(0,row-2):row+3,max(0,col-2):col+3]=-2
        if mid-c2.max()<gap: continue
        g=.5*np.array([c[row,col+1]-c[row,col-1],c[row+1,col]-c[row-1,col]])
        hxx=c[row,col+1]+c[row,col-1]-2*mid
        hyy=c[row+1,col]+c[row-1,col]-2*mid
        hxy=.25*(c[row+1,col+1]-c[row-1,col+1]-c[row+1,col-1]+c[row-1,col-1])
        H=np.array([[hxx,hxy],[hxy,hyy]])
        if hxx>=-1e-9 or np.linalg.det(H)<=1e-12:
            continue
        uv[i]=p[i]+[col-s,row-s]+np.clip(-np.linalg.solve(H,g),-.5,.5)
    ok=np.isfinite(uv[:,0])
    return dict(count=len(p),matched=int(ok.sum())),{
        "points_uv.npy":uv,"displacement_px.npy":uv-p,"zncc.npy":conf,"valid.npy":ok}


def ray_plane_project(r):
    q=r.q
    fields(q,["pixels_uv","intrinsics","world_from_camera","plane_normal","plane_offset_m"],["max_range_m"])
    u=r.array(q["pixels_uv"]).astype(float)
    need(u.ndim==2 and u.shape[1]==2 and 1<=len(u)<=500000 and not np.isinf(u).any(),"expected N x 2 rectified pixels")
    K=vec(r,q["intrinsics"],(3,3),"intrinsics")
    need(np.allclose(K[2],[0,0,1],rtol=0,atol=1e-9) and K[0,0]>0 and K[1,1]>0 and np.linalg.cond(K)<1e7,
         "invalid pinhole intrinsics")
    T=rigid(r,q["world_from_camera"])
    n=vec(r,q["plane_normal"],(3,),"plane normal")
    need(abs(np.linalg.norm(n)-1)<1e-6,"plane normal must be unit length")
    d=number(q["plane_offset_m"],-1e6,1e6,"plane offset")
    cap=number(q.get("max_range_m",100),.001,10000,"range cap")
    rays=np.c_[u,np.ones(len(u))]@np.linalg.inv(K).T@T[:3,:3].T
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    origin=T[:3,3]
    denom=rays@n
    scale=np.full(len(u),np.nan)
    np.divide(-(origin@n+d),denom,out=scale,where=abs(denom)>1e-6)
    valid=np.isfinite(scale)&(scale>0)&(scale<=cap)
    p=np.full((len(u),3),np.nan)
    p[valid]=origin+scale[valid,None]*rays[valid]
    return dict(count=len(p),valid_count=int(valid.sum())),{"points_m.npy":p,"valid.npy":valid}


def planar_surface_strain(r):
    from scipy.spatial import cKDTree
    q=r.q
    fields(q,["rest_xy_m","deformed_xy_m","support_radius_m"],["min_neighbors","max_neighbors"])
    a,b=(r.array(q[k]).astype(float) for k in ("rest_xy_m","deformed_xy_m"))
    need(a.shape==b.shape and a.ndim==2 and a.shape[1]==2 and 6<=len(a)<=60000 and
         np.isfinite(a).all() and not np.isinf(b).any(),"expected matched N x 2 planar points")
    radius=number(q["support_radius_m"],1e-6,100,"support radius")
    m=nint(q.get("min_neighbors",6),4,len(a),"min neighbors")
    k=nint(q.get("max_neighbors",min(32,len(a))),m,min(128,len(a)),"max neighbors")
    want=np.isfinite(b).all(axis=1)
    need(want.sum()>=m,"insufficient valid deformed points")
    I=np.flatnonzero(want)
    d,j=cKDTree(a[I]).query(a,k=k,distance_upper_bound=radius)
    F=np.full((len(a),2,2),np.nan)
    err=np.full(len(a),np.nan)
    for i in I:
        ix=I[j[i,np.isfinite(d[i])]]
        if len(ix)<m: continue
        c=a[ix]-a[ix].mean(0)
        y=b[ix]-b[ix].mean(0)
        if np.linalg.cond(c)>1000: continue
        A=np.linalg.lstsq(c,y,rcond=None)[0].T
        if np.linalg.det(A)<=1e-6: continue
        F[i]=A
        err[i]=np.sqrt(np.mean(np.sum((y-c@A.T)**2,axis=1)))
    E=.5*(F.transpose((0,2,1))@F-np.eye(2))
    return dict(count=len(a),valid_count=int(np.isfinite(err).sum()),support_radius_m=radius),{
        "deformation_gradient.npy":F,"green_lagrange_strain.npy":E,"fit_rms_m.npy":err,"valid.npy":np.isfinite(err)}


def pose_from_markers(r):
    import cv2
    q=r.q
    fields(q,["model_points_m","pixels_uv","intrinsics","max_error_px"],["distortion"])
    p=xyz(r,q["model_points_m"],10000)
    u=vec(r,q["pixels_uv"],(len(p),2),"pixels")
    K=vec(r,q["intrinsics"],(3,3),"intrinsics")
    need(len(p)>=6 and np.linalg.matrix_rank(p-p.mean(0))==3,"use at least six noncoplanar labelled points")
    need(K[0,0]>0 and K[1,1]>0 and np.allclose(K[2],[0,0,1]) and
         abs(K[0,1])<1e-9 and abs(K[1,0])<1e-9,"invalid OpenCV pinhole intrinsics")
    d=r.array(q["distortion"]).astype(float) if "distortion" in q else np.zeros(5)
    need(d.shape in ((4,),(5,),(8,)) and np.isfinite(d).all(),"use finite 4, 5 or 8 pinhole distortion coefficients")
    tol=number(q["max_error_px"],.01,50,"inlier pixel error")
    check,w,t,ix=cv2.solvePnPRansac(p,u,K,d,reprojectionError=tol,iterationsCount=250,flags=cv2.SOLVEPNP_EPNP)
    need(check and ix is not None and len(ix)>=6 and len(ix)>=.5*len(p),"pose not supported by markers")
    ix=ix[:,0]
    need(np.linalg.matrix_rank(p[ix]-p[ix].mean(0))==3,"marker inliers are coplanar")
    w,t=cv2.solvePnPRefineLM(p[ix],u[ix],K,d,w,t)
    R=cv2.Rodrigues(w)[0]
    T=np.eye(4)
    T[:3,:3],T[:3,3]=R,t[:,0]
    uv=cv2.projectPoints(p,w,t,K,d)[0][:,0,:]
    e=np.linalg.norm(uv-u,axis=1)
    valid=(e<=tol)&((p@R.T+t[:,0])[:,2]>0)
    need(valid.sum()>=max(6,.5*len(p)),"not enough front-facing refined inliers")
    return dict(camera_from_model=T, model_from_camera=np.linalg.inv(T), count=len(p), inliers=int(valid.sum()),
                rms_px=np.sqrt(np.mean(e[valid]**2))),{"inlier.npy":valid,"reprojection_px.npy":e}


def prismatic_axis_fit(r):
    from scipy.spatial.transform import Rotation
    q=r.q
    fields(q,["world_from_body","max_rotation_deg","min_travel_m"])
    poses=q["world_from_body"]
    need(isinstance(poses,list) and 4<=len(poses)<=5000,"need at least four metric poses")
    P=np.stack([rigid(r,x) for x in poses])
    rot=Rotation.from_matrix(P[:,:3,:3]@P[0,:3,:3].T).magnitude()
    lim=np.deg2rad(number(q["max_rotation_deg"],.001,45,"orientation change tolerance"))
    need(np.max(rot)<=lim,"orientation varies beyond prismatic tolerance")
    path=P[:,:3,3]
    mean=path.mean(0)
    _,s,V=np.linalg.svd(path-mean,full_matrices=False)
    a=V[0]
    if (path[-1]-path[0])@a<0: a=-a
    z=(path-mean)@a
    length=np.ptp(z)
    need(length>=number(q["min_travel_m"],1e-6,10,"minimum travel") and s[1]<.2*s[0],
         "weak or nonaxial translation")
    left=path-mean-z[:,None]*a
    return dict(axis_world=a,line_point_m=mean,travel_m=length,max_rot_deg=np.rad2deg(rot.max()),
                lateral_rms_m=np.sqrt(np.mean(np.sum(left**2,axis=1)))),{"coordinates_m.npy":z}
