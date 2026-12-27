"""MLS from volume states to all original render vertices. All coordinates in m."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter, map_coordinates
from softlab.skin import affine_map
from ego2sim.io import load, write, digest

def bind(asset, grid, run, out, name="bed", stride=5):
    meta = load(run/"summary.json")
    if (meta["mesh"] != digest(grid/"mesh.json") or
        meta["profile"]["blend"] != digest(asset/"rest.blend") or not meta[name]["passed"]):
        raise ValueError("Mismatch or failed checks")
    volume = np.load(grid/"volume.npz")
    rest = volume["x"].astype(float) - volume["translation"]
    with np.load(asset/"visual.npz") as visual:
        sizes = {k:len(visual[k]) for k in visual.files}
        xyz = np.concatenate([visual[k] for k in sizes]).astype(float)
    with np.load(run/(name+".npz")) as solver:
        nodes = solver["nodes"]
    if stride < 1 or 120 % stride or (len(nodes)-1) % stride:
        raise ValueError("Expected an integer downsample with first and last frame")
    out.mkdir(exist_ok=False,parents=True)
    from scipy.sparse import vstack
    W = vstack([affine_map(rest, xyz[j:j+4096], k=36) for j in range(0,len(xyz),4096)],format="csr")
    error = float(np.linalg.norm(W@rest-xyz,axis=1).max())
    report = dict(order=list(sizes),sizes=sizes, max_affine_error_mm=1000*error, input=digest(run/(name+".npz")),
                  mesh=meta["mesh"],fps=120//stride, support=name, frames=[])
    for n,x in enumerate(nodes[::stride]):
        y=(W@x).astype("f")
        if not np.isfinite(y).all():
            raise ValueError("Non-finite surface")
        # Diagnostic support surface from the FEM lower envelope. No feedback to the solver.
        relief = np.zeros((401,401),dtype="f")
        if name == "bed":
            ij=np.rint(x[:,1::-1]*500+200).astype(int)
            np.minimum.at(relief, tuple(ij.T), x[:,2])
            relief=gaussian_filter(minimum_filter(relief,size=9),sigma=4)
        # Display-only cloth interpolation. Honor both the volumetric lower
        # envelope and the mapped panel surface. Never move a solver node.
        if name == "bed":
            envelope=relief.copy()
            for _ in range(3):
                delta=np.zeros_like(relief)
                ij=y[:,1::-1]*500+200
                overlap=map_coordinates(relief,ij.T,order=1)-y[:,2]
                np.maximum.at(delta,tuple(np.rint(ij).astype(int).T),overlap)
                relief -= gaussian_filter(-minimum_filter(-delta,size=5),sigma=1.15)
        view_z=map_coordinates(relief, (y[:,1::-1]*500+200).T, order=1)
        offsets=np.cumsum([0,*sizes.values()])
        clearance={key:round(float(y[a:b,2].min()*1e3),3)
                   for key,a,b in zip(sizes,offsets,offsets[1:]) if key in meta["profile"]["fabric"]}
        report["frames"].append(dict(frame=n,time_s=n*stride/120,part_z_mm=clearance,
                                     max_display_adjustment_mm=float((envelope-relief).max()*1000) if name == "bed" else 0.,
                                     max_display_overlap_mm=float(np.maximum(0,view_z-y[:,2]).max()*1e3)))
        np.savez(out/f"{n:04d}.npz", x=y, relief=relief)
    write(out/"binding.json",report)
    print(report["frames"][-1])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("asset","grid","run","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--name",choices=["bed","board"],default="bed")
    parser.add_argument("--stride",type=int,default=5)
    bind(**vars(parser.parse_args()))
