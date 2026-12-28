![OpenR2S concept illustration of a robot arm and a digital object](docs/images/openr2s.png)

[简体中文](README.md) · **English**　｜　[Quickstart](#quickstart) · [Experiments](#gravity-in-a-tissue-extraction-simulation) · [Your data](#use-your-own-data) · [Use an agent](#use-an-agent) · [Simulation and rendering](#simulation-and-rendering) · [Apache-2.0](LICENSE)

# OpenR2S

**Build editable physics models from real interactions, replay recorded motions and design new robot tasks in simulation.**

[**Logos Robotics**](https://github.com/Logos-Robotics) · Human Experience In · Open Skills Out

We build modular tools for robotics. We separate object models, robot motions and evaluation methods so you can try new grasps and trajectories while keeping the model and the test criteria fixed.

OpenR2S is a Real-to-Sim toolkit for robotic manipulation and one of our first open-source projects. Fit parameters to motion or deformation in one recording, then test the predictions against another. You can also start with an existing object model, calibration data or robot trajectory.

## Quickstart

Use Linux and Python 3.11 or later. Run the following commands from the repository root. The first run uses only a CPU and needs no camera, robot or pretrained weights.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m openr2s demo --out runs/demo
python -m openr2s verify runs/demo
~~~

`demo` generates two synthetic videos, estimates motion parameters from the first and checks the prediction on the second. Open `runs/demo/track-2.csv` to compare observations, predictions and a constant-speed baseline frame by frame.

| Output | Contents |
| --- | --- |
| `case.json` | Input videos, scale, initial conditions and data split |
| `parameters.json` | Parameters saved after fitting |
| `track-*.csv` and `metrics.json` | Per-frame trajectories and per-clip errors |
| `manifest.json` | File inventory and digests used by `verify` |

Use a fresh output directory for each run. `verify` checks file integrity. Assess the physical model against independent observations.

## Gravity in a tissue extraction simulation

**How much does gravity change the shape of a tissue as a gripper pulls it out?** In the final simulated frame, the two upper corners sagged an average of **24.63 mm** below the grip point. With gravity off and the same gripper trajectory, the average fell to **1.01 mm**.

[![Final tissue meshes and mean upper-corner sag over time for identical gripper paths with and without gravity](docs/images/openr2s-tissue.png)](docs/reproduction.md#numerical-runs)

[Reproduce the tissue experiment](docs/reproduction.md#numerical-runs) · [Explore four object experiments](docs/reproduction.md#four-object-experiments) · [Select tools by scene](docs/scenes.md)

## From observations to new actions

![OpenR2S workflow from video observations and reference lookup to modelling, parameter identification and robot simulation](docs/images/workflow-en.svg)

- **Build an object.** Use keyframes, measurements and public references to identify parts and how they connect. Edit the visual mesh, collision shapes and joints independently.
- **Identify physical parameters.** Fit a model to observable quantities such as displacement, deformation or liquid level. Inspect the drive, fitted parameters and per-frame errors to find where the simulation diverges from the recording.
- **Try a different action.** Freeze the object parameters, then change the grasp, trajectory or environment. Replay a motion with one or two PiPER arms and check joint limits, speeds and end-effector poses.

## Experiment tools and engines

[RSI evaluation and replay](docs/review.md) re-scores sealed 3D predictions across solver revisions and checks individual interactions for regressions before explicit selection or rollback.

[Agent experiments](docs/agent-experiments.md) share one registry for algorithms, engines and trusted local extensions. Submit a task graph, compare matched validation rounds and explicitly freeze or roll back a configuration.

[Scene coverage](docs/scenes.md) includes joints, pinch, tetrahedral FEM, coupled impact, rods, cloth, grain piles and shallow waves. Use `python -m openr2s coverage` to inspect scope and runtime gaps.

[Optional simulation engines](docs/engines.md) include Newton, Warp, Taichi, SAPIEN PhysX and USD Physics export. The standalone Isaac Sim entry point awaits runtime validation.

[V7 production rendering and regression checks](docs/fidelity.md) support matched previews and Cycles output. The original film commands retain their behavior.

## Use an agent

Open the repository root in a client that supports Agent Skills. In Codex, invoke the [project skill](.agents/skills/openr2s/SKILL.md) with `$openr2s`. Replace the path in this message with your capture directory.

~~~text
$openr2s Inspect the recordings in data/captures/ and group them by object and complete interaction.
Separate measurements from assumptions, choose a testable target, build the model and fit its parameters.
Save the model, commands and validation records in a fresh run. Wait for model approval before planning a new action.
~~~

Other clients can read [AGENTS.md](AGENTS.md) and the skill directly, or use the [English task brief](openr2s/prompts/en.md) · [中文任务模板](openr2s/prompts/zh.md). Fill in the drive, prediction target, new action, network permissions and deliverables as needed.

The installed CLI can print the template offline. It reads no user footage and starts no agent.

~~~bash
python -m openr2s prompt --lang en
~~~

## Use your own data

### 1. Define the drive and the prediction target

Decide what is known at the start, what drives the interaction and what the model must predict. For example, a prescribed container tilt can drive a prediction of liquid height. Reserve subsequent measurements of the liquid level for scoring.

Preserve timestamps and record the scale, coordinate frames and units. Keep all views, crops and transcodes of the same physical event in one split. Hold out separate interactions for validation.

### 2. Choose an input

| Available data | Where to start |
| --- | --- |
| Raw video and object information | Prepare modelling clips and local vision weights using the [semantic configuration](examples/semantic.json). Review the classification manually. Online lookup is off by default |
| Calibrated side-view recordings | Fill in video paths, pixels per metre and initial speeds in the [rolling template](examples/rolling.json), then run `fit` |
| Geometry, trajectories or measurement arrays | Choose operations from the [catalog](toolbox/docs/toolbox_capabilities.json) and pass inputs and intermediate results through a JSON task graph |

The `fit` command currently handles planar rolling under a fixed camera. Record two distinct releases with motion toward image right and one visible green marker in each frame. Place the configuration and recordings in `data/`, replace the template values with measurements, then run the following commands.

~~~bash
python -m openr2s fit data/rolling.json --out runs/rolling
python -m openr2s verify runs/rolling
~~~

### 3. Extend the pipeline

For a different mechanism or material, choose a model for the motion and identify the quantities to track. Run `python -m openr2s catalog` to list operations. Use the [task graph template](examples/mass.json) to connect steps or adapt the [object recipes](recipes/objects) to add geometry, constraints and drives. Save the graph as `data/plan.json` and run it from the project root.

~~~bash
python -m openr2s graph data/plan.json --out runs/plan
~~~

The [pipeline guide](docs/pipeline.md) covers data splits, reference checks, parameter search, controls and model freezing.

## Simulation and rendering

Install only the extras your workflow needs. For rigid bodies, run `python -m pip install -e '.[rigid]'`. Use separate environments for Genesis and Blender.

| Extra | Purpose | Dependencies or external inputs |
| --- | --- | --- |
| `vision` | Local classification and optional public reference search | Matching ONNX weights, tokenizer and preprocessing configuration |
| `rigid` | Rigid contact, joints and mesh processing | MuJoCo 4.2.0 |
| `fluid` and `surface` | Sealed-vessel simulation and liquid surface reconstruction | Genesis 1.6.0 and compatible PyTorch, or saved particle states |
| `render` | Scene construction and film rendering | Blender 4.3, `rigid`, scene assets, robot meshes and fonts |

[PiPER trajectory checks](docs/reproduction.md#piper-trajectories) require a compatible V100 URDF. The trajectories are for simulation. Hardware deployment requires separate collision, torque and grasp validation.

The video workflow follows **real interaction → simulated environment → robot replay → new robot task**. The `assemble` command combines four prepared clips and writes a chapter index. See the [simulation and rendering guide](docs/reproduction.md) for scene setup, asset requirements and rendering commands.

## Contributing

Contributions to tracking, object modelling and simulation backends are welcome. Read the [contribution guide](CONTRIBUTING.md) and include units, assumptions and reproducible checks with each change.

## License

OpenR2S first-party code is licensed under the [Apache License 2.0](LICENSE). Check [asset permissions](ASSETS.md) separately for sample data, images, videos and models. Third-party dependencies retain their own licenses.
