"""Validate closed mesh in SI. Constrained Delaunay with boundary correspondence."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from continuum.solid import determinants
from ego2sim.io import write,load,digest

def validate(p):
    import re
    if not all(isinstance(p.get(k),str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',p[k]) for k in ('id','state')):raise ValueError('asset identity')
    dims=np.array(p['size_m'])
    if dims.shape!=(3,) or not np.isfinite(dims).all() or min(dims)<=.005 or max(dims)>2:raise ValueError('dimensions in metres')
    bounds={'mass_kg':(.001,20.),'young_pa':(100,2e7),'nu':(.001,.46),'beta_s':(.00001,.02),'alpha_s':(0,8),
            'mu_board':(.01,2.),'mu_pad':(.01,2.),'mesh_pitch_m':(.001,.06),'skin':(.1,5.),'seam':(.1,5.)}
    for k,(lo,hi) in bounds.items():
        if not lo<=p[k]<=hi:raise ValueError(k)
    if set(p['ranges'])!={'young_pa','beta_s','mu_board','mu_pad'}:raise ValueError('parameter schema')
    for k,(a,b) in p['ranges'].items():
        if not bounds[k][0]<=a<=p[k]<=b<=bounds[k][1] or a>=b:raise ValueError('bounds '+k)

def shell(v,f):
    import trimesh
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu':
        raise ValueError('bad surface')
    if not len(v) or not len(f):raise ValueError('empty mesh')
    if f.min()<0 or f.max()>=len(v) or len(np.unique(f))!=len(v):raise ValueError('surface indices')
    m=trimesh.Trimesh(vertices=v,faces=f,process=False)
    if not m.is_watertight or not m.is_winding_consistent or m.body_count!=1 or m.area_faces.min()<=1e-13:
        raise ValueError('one closed, consistently wound, nondegenerate surface required')
    if abs(m.volume)<1e-10:raise ValueError('empty volume')
    return abs(float(m.volume))

def build(path):
    import tetgen
    root=Path(path)
    a=load(root/'asset.json')
    validate(a)
    data=np.load(root/'surface.npz',allow_pickle=False)
    v=data['vertices'].astype(float)
    f=data['faces']
    if f.dtype.kind not in 'iu' or np.any(f>=len(v)) or np.any(f<0):raise ValueError('indices')
    f=f.astype(np.int32)
    dims=np.ptp(v,axis=0)
    if not np.allclose(dims,a['size_m'],rtol=.03,atol=.0003):raise ValueError('check units and dimensions')
    translation=np.r_[-(v.max(0)[:2]+v.min(0)[:2])/2,-v.min(0)[2]]
    v+=translation
    expected=shell(v,f)
    # Millimetres for TetGen. Unit conversion is reversed before validation.
    tg=tetgen.TetGen(v*1000,f)
    pitch=a['mesh_pitch_m']*1e3
    x,t,_,_=tg.tetrahedralize(order=1,nobisect=a.get('keep_boundary',False),minratio=1.65,mindihedral=8,fixedvolume=True,maxvolume=pitch**3/3,quiet=True)
    x=x.astype(float)/1000
    t=t.astype(np.int32)
    if len(t)>150000 or t.min()<0 or t.max()>=len(x) or len(np.unique(t))!=len(x):raise ValueError('tetrahedron index or budget')
    reverse=determinants(x,t)<0
    t[reverse]=t[reverse][:,[0,2,1,3]]
    vol=determinants(x,t)/6
    edges=x[t[:,[0,0,0,1,1,2]]]-x[t[:,[1,2,3,2,3,3]]]
    quality=12*(3*vol)**(2/3)/(edges**2).sum((1,2))
    if not np.isfinite(vol).all() or vol.min()<=1e-14 or quality.min()<.03 or not np.isclose(vol.sum(),expected,rtol=1e-4,atol=1e-12):
        raise ValueError(('invalid tets',float(vol.min()),float(quality.min()),vol.sum(),expected))
    faces=t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    _,ix,n=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=faces[ix[n==1]]
    ids=np.unique(boundary)
    delta,index=cKDTree(x[ids]).query(v)
    if n.max()>2 or delta.max()>1e-6:raise ValueError('boundary mapping')
    np.savez_compressed(root/'volume.npz',x=x.astype('f'),t=t,vol=vol,boundary=boundary,source_nodes=ids[index],translation=translation)
    meta=dict(volume_m3=float(vol.sum()),volume_error=float(abs(vol.sum()/expected-1)),min_quality=float(quality.min()),
        vertices=len(x),tets=len(t),surface_nodes=len(ids),max_mapping_error_m=float(delta.max()),density_kg_m3=a['mass_kg']/vol.sum(),
        hashes={name:digest(root/name) for name in ('asset.json','surface.npz','volume.npz')})
    write(root/'mesh.json',meta)
    print(a['id'],meta)

def read_volume(path):
    root=Path(path)
    signed=load(root/'mesh.json')['hashes']
    if set(signed)!={'volume.npz','asset.json','surface.npz'}:raise ValueError('mesh manifest')
    for name,h in signed.items():
        if digest(root/name)!=h:raise ValueError('asset changed')
    a=load(root/'asset.json')
    validate(a)
    with np.load(root/'volume.npz',allow_pickle=False) as d:
        v,t,vol=d['x'],d['t'],d['vol']
    if not np.allclose(determinants(v,t)/6,vol,rtol=.001,atol=1e-14) or min(vol)<=0:raise ValueError('rest volume')
    return a,v,t,vol
if __name__=='__main__':
    import sys
    build(sys.argv[1])
