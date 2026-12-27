# Shark gravity and support experiment

The graph keeps the original OBJ04 single-mode fit and adds an independent gravity experiment. Run from the checkout with the same external V2 Genesis environment as the [pendant](fidelity.md), including Blender 4.5, SciPy, libigl and trimesh. Set OPENR2S_V2 and OPENR2S_V2_PYTHON. The V2 checkout is read-only.

~~~bash
python -m openr2s graph examples/shark_support.json --out runs/shark
python -m openr2s verify runs/shark
~~~

The first operation, shark_mesh, exports the undeformed visual asset, joins two panels and four fins with the V2 voxel union procedure at 2.5 mm and calls its lattice builder. Available pitches in mm are 11, 12, 13 and 14. The study uses 11. Each occupied cell gets one centre and twelve tetrahedra. The measured volume error compares the discretization with the voxel union. It does not measure error relative to the toy.

The second operation, shark_support, takes the verified mesh, a physical device and an optional starting roll offset in degrees from belly-up. It solves two seconds without a hand or prescribed tail motion. The collision mesh starts 0.5 mm above the support. The two environments share their initial geometry and drive. The hard board uses Coulomb projection. The compliant bed uses distributed unilateral springs and dashpots, downward projected triangle area, Coulomb friction and a rigid backing 60 mm below the free surface. Neither model includes fabric self-contact or a full mattress continuum. Internal volume corrections use common per-tet relaxation and include blocked normal corrections in the reported support load.

The material and boundary values are engineering priors. The default mass is 0.23 kg, Young's modulus 7500 Pa, Poisson ratio 0.25 and friction coefficient 0.48. Foundation stiffness is 18000 N/m³ and damping is 550 N·s/m³. Vary hz between 1920 and 3840, and compare grid resolutions. Inspect both board and bed in settle/output/solve/summary.json. The graph promotes only a bed scene when bed checks pass. Inspect the board control separately. A 0 degree start on the hard board inverted an element at 1920 Hz. At 3840 Hz the minimum signed volume ratio was positive but only 0.037. Do not assume accuracy for such large local compression. The checks require positive local volumes, rigid-base intrusion below 0.1 mm, nonempty final contact, late mean normal load within 5 percent of weight, and motion over the last 30 samples below 1 mm at the centre of mass and 3 mm at every node.

Set render to last for a static scene, movie for 49 inclusive samples at 24 Hz, or none for numeric outputs only. The scene handle is available as settle/scene. Mapping uses 36-neighbour moving least squares on the original mesh vertices. The rendered bed interpolates the lower envelope and accounts for mapped surface overlap. It does not change the solver. See skin/binding.json for the display-only adjustment. All NPZ coordinates are in metres. Each row of the node history is taken at 120 Hz. The settled Blender file is static. No measured force, held-out validation, hand interaction or new-action prediction is implied.
