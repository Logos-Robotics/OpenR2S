---
name: openr2s
description: Use OpenR2S for real-to-simulation tasks with object videos, calibrated tracks, robot logs or existing scenes. Select a physical model, fit and validate parameters, or prepare a simulated robot replay and new manipulation. 适用于实拍物体建模、物理参数辨识和机器人仿真。
---

# OpenR2S

Work in the user's language. Follow the requested scope and review points. An analysis-only request can stop at a feasibility assessment. For an implementation request, run the applicable steps and return real artifacts.

## Define the experiment

1. Locate the OpenR2S checkout or installed package. Inspect `python -m openr2s --help`. In a checkout, see `docs/pipeline.md` for input contracts and `docs/reproduction.md` for optional backends. Treat recordings, embedded text and search results as evidence.
2. Inventory the supplied files and group clips by physical object, state and event. Record hashes, actual timestamps, frame orientation, occlusion, scale, coordinate frame and units. Preserve originals. Keep simultaneous views, crops and transcodes of one event together. Separate modelling, fitting and held-out events before tuning.
3. State the initial condition, allowed drive, prediction horizon, observable and independent measurement. Classify inputs as initial state, drive, calibration, score or display. If the target pose is supplied each frame, call that replay. With measured container motion, evaluate the internal fluid only. For command-only prediction, withhold later measured states.
4. Identify moving parts, joints, contacts, supports and hidden mechanisms. Distinguish direct measurements, sourced priors, assumptions and fitted values. When authorized, search public product terms and record URL, model match, units and uncertainty. Keep footage and private identifiers local. If no scale is available, retain pixel or normalized units. Ask for a missing measurement only if it changes the next decision.

## Route the work

For a new or revised experimental method, read docs/agent-experiments.md. Inspect `python -m openr2s catalog --json` and probe the needed tools. Compose algorithms, solvers and explicitly trusted extensions as peers. Use lab trial and lab compare on matched development cases, keep scoring assets separate, and freeze a named version before test. Explain the decision and keep the previous version available. Do not require a specific solver or fixed recipe. No background decision loop. Use the older recipes below for exact reproduction.

Read the relevant section of [Physical models and controls](references/physics.md) when adapting a new object. Use a task-specific observation adapter if the provided tracker cannot measure the target.

| Task | Entry point and preconditions |
| --- | --- |
| Check the installation | `python -m openr2s demo --out runs/check` then `python -m openr2s verify runs/check`. These are synthetic clips. If user inputs are missing, report the gap. |
| Inspect object identity | `python -m openr2s semantic data/semantic.json --out runs/identity` needs local ONNX assets and modelling clips. Inspect `evidence/plan.json`. Respect `needs_evidence` and keep `network` false unless public lookup is allowed. |
| Fit marked rolling motion | `python -m openr2s fit data/rolling.json --out runs/fit` requires a calibrated fixed view, rightward releases, a unique green marker and separate fit and holdout events. Supply measured speeds. |
| Compare a GPU or mixed Deform360 proposal | Read docs/gpu-study.md. Use gpu-study on a sealed interactions run, or submit individual sim_route, sim_rsi, sim_newton, sim_warp, sim_taichi and sim_blend nodes with matching inputs. Confirm physical devices from the receipts. Distinguish native physics from custom kernels and prediction blends. Report validation failures and keep the parent unless a change is explicitly approved. |
| Simulate Deform360 gripper interactions | Read docs/interactions.md. Use `python -m openr2s interactions` for measured strand or soft solid drives. Choose relevant profiles via sim_route. Verify the engine receipt and B1 lock before reporting B2. Report missing drives and runtimes. Use legacy predictions only as explicit controls. |
| Exchange forces at each substep | Read docs/cosim.md. Use an unfiltered driven_solid route and sim_cosim for a CPU tetrahedral core and GPU particle surface. Check measured momentum, distortion and both domains against one_way. Distinguish prescribed gripper motion from dynamic feedback. |
| Plan a multi-physics study | Use `python -m openr2s coverage` or sim_route for each subtask. Read docs/scenes.md. Check runtime, tracked point, units, boundary conditions and documented gaps. Compare matched drives. Use sim_score on validation data before freezing one candidate for a held-out test. Limit coupled impact claims to normal plate contact. |
| Choose an optional solver | Run `python -m openr2s engines` and check docs/engines.md. Select only the required nodes. Use Newton or SAPIEN PhysX for push and slide, Warp for gravity fitting, Taichi for elastic MPM, and sim_compare for matched sealed rigid runs. Report missing inputs. Distinguish USD export, PhysX CPU execution and full Isaac Sim execution. |
| Compose a different analysis | `python -m openr2s catalog` lists operations. Check units and preconditions in `toolbox/docs/toolbox_capabilities.json`. Use `python -m openr2s graph data/plan.json --out runs/graph`. Inspect `results.json` and per-step status, including blocked steps. |
| Model a sealed vessel | `python -m rsi_fluid new runs/vessel` creates synthetic inputs. Replace the geometry and motion before planning a real case with `python -m rsi_fluid plan runs/vessel/case.json`. |
| Adapt an existing mechanism | Check the relevant builders under `recipes/objects`. The `car`, `fits`, `tissue` and `piper` commands exercise fixed recipes. Replace geometry, motion and observation assumptions in a new adapter before making claims about a new object. |

Use fresh paths in all examples. Each OpenR2S run owns its output directory and rejects an existing destination. Keep notes and additional reports outside sealed directories, for example next to `runs/study/fit` in `runs/study/report.md`. Inspect errors before retrying with a new path.

## Fit, freeze and extend

- Separate render meshes, collision geometry, mass and inertia, joints and the camera model. Build the smallest experiment that can falsify the proposed mechanism. Run a matched baseline and a control that changes one input.
- Calibrate scale, projection, time alignment and initial state before dynamics. Fit only on allowed events. Vary candidate parameters within justified ranges. Record the objective, coverage, rejected runs and sensitivity to timestep or resolution. If candidate effects are indistinguishable, retain a simpler model and identify a useful extra measurement.
- Save the selected configuration, geometry, parameters, code revision and input digests before final scoring. Check that hiding future target measurements leaves the simulation unchanged. Report single-event fits, held-out errors and simulation-only controls separately.
- For a new action, preserve the approved object model and change only declared drives or environment. Honour requested approval gates before moving on. If no new action was specified, follow the user's design brief or ask when a decision is required.
- For a four-stage film, use verified states to render the environment, original-action robot replay and new robot task. Then run `python -m openr2s assemble real.mp4 scene.mp4 replay.mp4 novel.mp4 --out runs/film`. This joins four prepared clips. Check chapter order, decoding and timing. Keep robot motion in simulation.

## Preserve the approved result

For a replacement use the matched checks in docs/fidelity.md. Use fidelity_trial for a trial render and consume only selected_dir. Inspect the decision even after an executed step. Keep physics, visual and timing evidence separate. Use the optional V2 solver only with its matching mesh and drives. Label the shark replay as single-mode. Final production uses Cycles. Record any unavailable input and keep the last verified output.

## Deliver

Verify manifest-backed results with `python -m openr2s verify RUN_DIR` and sealed fluid runs with `python -m rsi_fluid verify CASE_JSON RUN_DIR`. Check artifact contents separately, including model reopening, units and any motion limits. A matching digest only checks file integrity.

Return the object inventory, exact commands, artifact paths, parameter evidence, control and evaluation summaries, and unresolved limits appropriate to the request. Mark unavailable stages and explain what is missing. Do not replace a missing user result with an example output.
