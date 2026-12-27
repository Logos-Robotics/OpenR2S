from pathlib import Path
import sys
import numpy as np
from ego2sim.io import write,load,digest
from softlab.mesh import shell
from softlab.lattice import grid

def profile(root):
    with np.load(root/"joined.npz") as d:
        volume = shell(d["x"],d["f"])
        dims = np.ptp(d["x"],axis=0)
    material = dict(id="shark_55", state="assumed_filling", blend=digest(root/"rest.blend"),
        size_m=dims, mass_kg=.23, alpha_s=6., beta_s=.002, young_pa=7500., nu=.25,
        mu_board=.48, mu_pad=.7, skin=1., seam=1.,
        ranges=dict(young_pa=[1500,30000], beta_s=[.0001,.01], mu_board=[.05,1.4],mu_pad=[.1,1.5]),
        input="Engineering priors only; mass and stiffness not measured.", volume_m3=volume,
        **load(root/"parts.json"))
    write(root/"asset.json", material)

if __name__ == "__main__":
    root=Path(sys.argv[1])
    profile(root)
    pitch = int(sys.argv[2])
    grid(root,root.parent/("grid"+str(pitch)),float(pitch))
