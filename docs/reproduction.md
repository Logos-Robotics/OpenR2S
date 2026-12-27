# Reproduction guide

Use a fresh path for each run. All commands assume a source checkout and Linux. Keep large caches outside the repository. The CLI examples use separate processes for optional solvers.

## Sealed fluid

Use a separate environment with a compatible PyTorch build and Genesis 1.6.0. The packaged column is synthetic. Run the inexpensive plan before importing Genesis. The CLI rejects fitting on held-out clips.

~~~bash
python -m pip install -e '.[fluid]'
python -m rsi_fluid plan column
python -m rsi_fluid run column --variant water --backend cpu --clips 1 --out runs/pilot
python -m rsi_fluid run column --variant water --backend cpu --out runs/water
python -m rsi_fluid run column --variant control --backend cpu --out runs/control
python -m rsi_fluid verify column runs/water
python -m rsi_fluid verify column runs/control
python -m rsi_fluid compare column runs/water runs/control --labels rsi_fluid/examples/column/synthetic_gauges.json --report runs/levels.json
python -m rsi_fluid mesh column runs/water --clip 1 --frame 0 --out runs/surface.obj
~~~

The CPU reference produced 180 particles and a 1,956-face surface for the first frame. Synthetic level errors were 2.191% and 1.828% of vessel height on the fit clip. The smaller error selects a numerical candidate on these gauges only. The older pet596 numeric fixture is a separate regression case. The historical raw archive needed by the archive06 maintenance command is external.

For a new case use `python -m rsi_fluid new runs/my_vessel`. Edit both case.json and motion.csv. The inner radius profile and pivot use mm. Motion uses elapsed seconds, translations in metres and continuous angles in radians. Start upright. A variant defines water fraction, solver viscosity and a three-axis particle grid. Keep the source, fit and holdout recording IDs disjoint. Verify mass and wall clearance against particle coordinates before interpreting a smoothed display mesh.

## Four object experiments

The original simulation stills below show the task setups. The scripts use object-specific annotations and prescribed drives. For a new object, start with the [pipeline guide](pipeline.md).

| Ramp launch | Threaded cap and pouring |
| --- | --- |
| ![Arm pushing the car onto a ramp](images/car.jpg) | ![Two arms removing a cap and pouring water](images/bottle.jpg) |
| **Sheet extraction** | **Two-arm carry** |
| ![A single sheet hanging from the gripper](images/tissue.jpg) | ![Two arms passing a plush toy over the bin rim](images/shark.jpg) |

### Numerical runs

~~~bash
python -m openr2s fits --out runs/fits
python -m openr2s tissue --out runs/tissue
python -m pip install -e '.[rigid]'
python -m openr2s car --out runs/car
~~~

- The car fit reads 50 rows from [rim.csv](../recipes/objects/car/rim.csv). Each row contains a frame index, rim and table tracking data, and two estimates of displacement in projected wheelbases. Frames 94–98 estimate launch speed. Frames 99–136 score the fit. The 79.4 mm wheelbase and 135 g mass are modelling assumptions. The fitted acceleration coefficients are about 0.1205 m/s² and 0.5285 s⁻². These identify a net drive under the assumed scale. The subsequent MuJoCo run converts it to wheel torque and reports about 1.23 px projected RMSE. See evaluation/mj_checks.json under the car run.
- The water example fits seven meniscus readings. It reports 0.443 fill, about 272 mL. Model geometry, pivot and viewing-angle assumptions are specific to this capture.
- The paper-pack and plush fits use one release each. The observed offsets are included as numeric annotations. These errors do not evaluate a robot on new recordings.
- The tissue experiment solves 450 samples at 30 fps with 24 physical substeps per frame. The C solver requires a Linux C11 compiler and runs two trajectories. At the end, mean upper-corner sag was 24.63 mm with gravity and 1.01 mm without it. Interfold exposure was 65.66 mm and zero with zero overlap. The hidden stack is a feed coordinate. Self-contact, tearing and measured gripper friction are outside the model.
- The car recipe triangulates a procedural high-detail visual loft and simulates independent collision shapes in MuJoCo. Inspect simulation/rx7.xml and slope/scene.xml. The ramp is 48 mm high and the spring starts unwound. At 1,200 and 2,400 Hz the pre-stop position discrepancy was 0.383 mm with MuJoCo 4.2.0. A comparison with 3.15.0 produced 82.7 mm under the same recipe. Keep the specified solver version and inspect the control where the pusher stays parked.

### Reading the controls

![Car displacement residual and mean corner sag of the extracted sheet](images/controls-en.svg)

[中文图例](images/controls-zh.svg)

The left panel shows the projected position residual on the fitting sequence. The right panel holds the gripper path fixed and changes gravity in the sheet solver. These controls do not measure accuracy on independent physical interactions.

## PiPER trajectories

Provide your own compatible [PiPER description](https://github.com/agilexrobotics/piper_ros). The directory must contain piper_description_v100.urdf. The reference file has SHA-256 `f45e318ad58339945e5845f4e7a6db22dd334c1f8d4f1f1004285b6fd3be8529`. The checker validates the joint arrangement and axes. Inspect geometry and TCP independently for other revisions.

~~~bash
export OPENR2S_PIPER="$HOME/robot-assets/piper-v100"
python -m openr2s piper runs/car --fits runs/fits --out runs/piper
python -m openr2s verify runs/piper
~~~

With the fits directory supplied, the script checks the recorded-action replays as well as the new tasks. It uses the simulated wheel states, prescribed tilt and the two fitted recovery curves. It does not read the original videos. Omit the fits argument to run only the four new actions.

| Object | Replay frames | New frames | New action arms |
| --- | ---: | ---: | ---: |
| Car | 144 | 463 | 1 |
| Bottle | 151 | 649 | 2 |
| Tissue | 159 | 450 | 1 |
| Shark | 160 | 480 | 2 |

To compare with an existing export, read same_ik.csv and new_ik.csv in each task directory. Each row contains elapsed seconds, six revolute joint angles in radians and two prismatic joint offsets in metres per arm. For the reference comparison, multiply each value by 10⁷, round to the nearest integer and compare the resulting tables in frame order. All eight tables matched, including the flexible-sheet revision. The original exports are private.

Joint range, velocity and FK residuals are checked against the prescribed poses. These tests do not measure collision forces, torque, grasp stability or safety on real hardware. The cap uses a 6.4 mm assumed lead, three 150-degree turns and 8 mm of axial travel. The water and tissue examples use prescribed trajectories. The plush move uses two grasp points and approximate sag.

## Original rendering workflow

The complete film renderer is an optional adapter for provisioned captures. The numeric demos above can run independently. Blender 4.3, PyMCubes, a CJK font, matching capture manifests, approved assets, PiPER meshes and open-fluid states are additional inputs. The CLI does not distribute a film or synthesize missing recordings. Keep the renderer environment separate from the Genesis environment, and enable Python assertions.

1. Prepare each capture with a frame clock, metric reference and manual anchors. The original car scripts in `recipes/objects/car` use media, track, identify, studio, scene and simulate. The shared recipe for the other three uses batch, liquid or response, mode for recovery, printwork and make. Align the clip numbers, masks, landmarks and split before changing cameras or objects. Edit the hard-coded observations in these reference recipes for new studies.
2. Prepare the four approved asset directories under `$OPENR2S_WORK/delivery/objects`. The names are OBJ01/v04, OBJ02/v01, OBJ03/v01 and OBJ04/v01. Supply manifest.json, evaluation/best_params.json and evaluation/freeze.json containing a sha256 map of approved relative paths. The render checker lists remaining requirements. Confirm the models before planning a new action.
3. The open-pour recipe uses seed.npz from the numerical fits. Run `recipes/objects/manipulation/pour.py pilot` then the same script without pilot from a fresh working directory containing the seed. Use a single permitted GPU by UUID via CUDA_VISIBLE_DEVICES. This is an optional CUDA operation. Inspect all four trials, bottle and receiver geometry, escaped particles and mass balance. The film recipe selects open2 for its specific 145 mm translation and 124° tilt. The original archived simulation counted 1,400 of 1,400 particle centres in the glass at the end. This historical count has not been independently reproduced in this checkout. Change the candidate, arm trajectory and metadata together when using new inputs. A sealed simulation cannot stand in for a pour.
4. Provide the resulting open0 through open3 NPZ files, glass and openPET OBJ/URDF pairs under `$OPENR2S_WORK/records/objects/B`. Supply the approved sealed fit separately. Keep all URDF and DAE files in OPENR2S_PIPER. Supply the actual CJK font file via OPENR2S_FONT and unmodified camera files via V6_VIDEOS.
5. Build, inspect, then render in an isolated copy. The optional run step writes scene and video outputs into that copy. For the third object use the final tissue directory in place of the intermediate B/OBJ03. Blender shape keys store sampled geometry. Re-solve after changing the drive.

~~~bash
python -m pip install -e '.[render,rigid]'
export OPENR2S_WORK="$HOME/r2s-study"
export V6_VIDEOS="$HOME/r2s-inputs"
export OPENR2S_PIPER="$HOME/robot-assets/piper-v100"
export OPENR2S_FONT="$HOME/fonts/NotoSansCJK-Regular.ttc"
python recipes/render.py build --work "$OPENR2S_WORK"
python recipes/render.py check --work "$OPENR2S_WORK"
python recipes/render.py run --work "$OPENR2S_WORK"
~~~

The port was tested for native compilation, the independent simulations, the PiPER kinematics and generic four-clip assembly. The private capture-dependent Blender and CUDA production sequence has not been rerun in this checkout.
