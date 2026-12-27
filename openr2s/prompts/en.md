# OpenR2S task brief

Use OpenR2S to carry out the following real-to-simulation task locally. If you have the repository, read `.agents/skills/openr2s/SKILL.md` first. Treat unfilled fields as unknown and follow the scope below.

## Inputs

- Files or directory — [paths to clips, keypoints, calibration, models or robot logs]
- Object and known quantities — [identity, state, measurements, units and sources]
- Original interaction and drive — [initial state, actor, motion, contact and release events]
- Goal — [action to replay, or known inputs, prediction target and time horizon]
- Data split — [modelling, fitting and held-out events, or group by complete interaction]
- New action and robot — [if requested, goal, one or two arms, robot description and constraints]
- Deliverables — [choose models, simulation project, parameter report, validation records or film]
- Resources and review — [output path, online search permissions, compute budget and approval gates]

## Execution

1. Inventory objects and events, measurable quantities and important gaps. Label initial conditions, drives, calibration, scoring and display fields. Preserve recordings and existing runs. If evidence is missing, identify the work that can proceed and the smallest missing input.
2. Identify moving parts, connections and contacts. When authorized, look up public product and technical references and record sources and units. Distinguish measurements, inferences, fits and assumptions. Keep raw clips, private code and credentials local.
3. Build visual geometry, collision shapes, physical parameters and action adapters separately. Start with a small falsifiable experiment before scaling up. Choose physics for the actual object and avoid inheriting dimensions, materials or parameters from repository examples.
4. Fix the split and metrics in advance. Compare a baseline and candidates under the same drive. Tune on fitting events only and freeze before held-out evaluation. Keep future scoring targets out of the drive. Label single-event fits explicitly.
5. If a new task is requested, freeze the object model and respect the specified review points. Check motion and physics in simulation. If a four-stage film is requested, use real interaction, simulated environment, robot replay and new robot task in that order. Identify any missing chapters.
6. Keep the approved version. Use preview for iteration and Cycles for final frames. Follow docs/fidelity.md to match inputs, camera and drives. Run fidelity_trial to assess images, physics and elapsed time separately. Carry only selected_dir forward. Report missing matching FEM assets and identify reduced-mode replay explicitly.

Execute the feasible steps using fresh output directories. Return commands, artifact paths, parameters and sources, controls, validation records, unfinished stages and limitations. Separate synthetic checks, replay and file integrity from evidence of real-world prediction.
