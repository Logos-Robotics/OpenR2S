"""Build the metric vehicle without Blender. Triangulation affects only visual geoms."""
import sys
from pathlib import Path
import numpy as np
import scene
from shape import build, colors, parts, scale
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"manipulation"))
import slope
from common import dump, tab


def geometry(folder):
    vertices, faces, links, materials = [], [], [], []
    n = 0
    for (part, name, finish, smooth), (v, polys) in build().items():
        tri = [(poly[0], poly[i], poly[i+1]) for poly in polys for i in range(1,len(poly)-1)]
        vertices.append(np.asarray(v)*scale)
        faces.append(np.asarray(tri,dtype=np.int32).reshape(-1,3) + n)
        links.extend([list(parts).index(part)]*len(v))
        materials.extend([list(colors).index(finish)]*(3*len(tri)))
        n += len(v)
    np.savez_compressed(folder/"geometry.npz", v=np.vstack(vertices), f=np.vstack(faces),
                        id=links, pivots=np.array(list(parts.values()))*scale,
                        names=list(parts), mids=materials, colors=list(colors))
    return n, len(materials)//3


def main(folder):
    scene.R = folder
    scene.sim = folder/"simulation"
    scene.sim.mkdir()
    vertices, triangles = geometry(folder)
    scene.create()
    slope.old = lambda i: folder
    slope.out = lambda i: folder
    xml = slope.scene(.048)
    frames, pushed = slope.sim(xml,1200,True)
    fine, refined = slope.sim(xml,2400,True)
    _, unforced = slope.sim(xml,1200,False)
    tab(folder/"trajectory.csv", "t_s x_m y_m z_m qw qx qy qz hatch left right fl fr rl rr vx_m_s pusher_x_m".split(), frames)
    dump(folder/"result.json",dict(vertices=vertices, triangles=triangles, nominal=pushed,
        half_step=refined, no_push=unforced,
        max_pre_stop_difference_mm=1000*np.abs(frames[frames[:,0]<2.1,1]-fine[fine[:,0]<2.1,1]).max()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
