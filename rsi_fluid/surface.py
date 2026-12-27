"""Local-frame reconstruction. Never feed the smoothed mesh into parameter scoring."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .model import require
from .pipeline import verify_run, inspect_clip


def surface(v, p, d):
    try:
        from skimage.measure import marching_cubes
        def iso(field):
            return marching_cubes(field, 0., allow_degenerate=False)[:2]
    except ImportError:
        from mcubes import marching_cubes
        def iso(field):
            return marching_cubes(field,0.)
    step = d*.46
    margin = step*4
    extent = v.radius+margin
    origin = np.array([-extent,-extent,-v.pivot*v.unit-margin])
    size = np.ceil(np.array([2*extent,2*extent,v.h[-1]*v.unit+2*margin])/step).astype(int)+1
    require(np.prod(size)<6000000,"mesh volume too large for quick reconstruction")
    shape = tuple(size)
    q = (p-origin)/step
    base = np.floor(q).astype(int)
    x,y,z = (q-base).T
    idx = np.ravel_multi_index(base.T,shape)
    su = np.zeros(np.prod(size),np.float32)
    for i,u in enumerate((1-x,x)):
        for j,w in enumerate((1-y,y)):
            for k,b in enumerate((1-z,z)):
                np.add.at(su,idx+(i*size[1]+j)*size[2]+k,u*w*b)
    grid = np.moveaxis(np.indices(shape,dtype=np.float32),0,-1)*step+origin
    wall = v.clearance(grid)*.001
    sig = .71*d/step
    corr = gaussian_filter(np.clip(.5+wall/step,0,1),sig,mode="constant")
    density = gaussian_filter(su.reshape(shape),sig,mode="constant")*(d/step)**3/np.maximum(.08,corr)
    target = len(p)*d**3
    lo,hi = .12,.88
    best = None
    for _ in range(10):
        level = (lo+hi)*.5
        field = gaussian_filter(np.minimum((density-level)*d*2,wall-.02*d),.43)
        if field.max()<=0:
            hi = level
            continue
        points,faces = iso(field)
        vertices = points*step+origin
        a,b,c = vertices[faces].transpose(1,0,2)
        vol = float((a*np.cross(b,c)).sum()/6)
        error = abs(abs(vol)-target)/target
        if best is None or error<best[0]:
            best = (error,vertices,faces if vol>0 else faces[:,::-1],abs(vol))
        if error<.001:
            break
        if abs(vol)>target:
            lo = level
        else:
            hi = level
    require(best and best[0]<.02,"unresolved surface volume, refine the simulation")
    error,vertices,faces,vol = best
    edges = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,counts = np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    require((counts==2).all(),"open or non-manifold mesh")
    return vertices,faces,vol


def export(case,folder,i,frame,out):
    receipt = verify_run(case,folder)
    key = receipt["plan"]["variant"]
    require(i in receipt["plan"]["clips"],"clip missing in requested run")
    xyz,_ = inspect_clip(case,key,i,folder/f"clip{i}.npz")
    require(0<=frame<len(xyz),"invalid frame index")
    n,d = case.resolution(key)
    v,f,vol = surface(case.vessel,xyz[frame],d)
    with out.open("x",encoding="ascii") as stream:
        stream.write("# V6 fluid surface | metres | vessel coordinates | Z up\n")
        np.savetxt(stream,v,fmt="v %.10f %.10f %.10f")
        np.savetxt(stream,f+1,fmt="f %d %d %d")
    return dict(state="exported",clip=i,frame=frame,faces=len(f),volume_ml=vol*1e6,target_ml=n*d**3*1e6)
