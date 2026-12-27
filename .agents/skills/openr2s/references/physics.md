# Physical models and controls

Choose the branch that predicts the observable. For mixed interactions, define which state passes from one branch to the next. Keep physical time independent of video playback speed.

## Rolling, sliding and contact

- Establish the measurement plane, positive direction, reference length and release time. The built-in rolling tracker expects one green component of at least 25 pixels per frame, at least 10 frames and at most 15 seconds per clip. Trim between release and first impact. Supply a separately estimated initial speed and pixels per metre in the motion plane.
- The bundled drive law is `a = max(0, a₀ − kx)`. It estimates effective acceleration and decay. For braking, sliding or rolling with impacts, choose an appropriate contact model. A single position trace does not separate spring torque, transmission ratio, mass and friction.
- For rigid motion, use distinct collision shapes and visual meshes. Check contact onset, separation velocity, penetration, rest drift and energy. Compare against constant speed or no push under the same initial conditions. Repeat a critical interval with half the timestep.

## Compliant objects and sheets

- For a release response, track displacement relative to a stable anchor. Estimate an equilibrium and compare a damped mode to a static or default baseline. Label pixel fits and fitted stiffness-to-mass ratios as such. Do not infer an absolute modulus without a suitable load and geometry.
- For a sheet, track the gripped edge separately from free corners. Check extension, sag, clearance and the release event. Repeat the same drive without gravity. If interfold transport is modelled, remove overlap and check whether the following sheet still moves. State which folds and contacts are reduced to a feed model.
- Use a deforming mesh for spatial bending. A cached deformation can support a new view. Re-solve when changing the drive, material, support or timing.

## Sealed and open liquids

- `rsi_fluid` assumes a sealed, approximately axisymmetric rigid vessel, initially upright. Provide inner radii by height and a pivot in mm. The motion header is `clip,time_s,x_m,z_m,theta_rad`. X and Z are translations in metres, and tilt is a continuous rotation about Y. Each clip starts at zero relative pose and time. Keep model, fit and holdout IDs disjoint.
- Run `plan` to inspect particle count, memory and clock. Start with a short CPU pilot. Use `run`, `verify` and `compare` as described in `docs/reproduction.md`. Compare only fitting clips with the same drive and backend. Report finite state, active count and wall clearance. Use particle positions for scoring and the reconstructed surface for display.
- For pouring, build an open mouth and receiver. Carry pose, velocity and fill through the opening event. Partition particles into source, receiver, airborne, spilled and unresolved sets. Check the total every frame. Hiding a cap on a sealed simulation cannot model outflow. The repository's CUDA pouring script needs task-specific geometry and inputs.

## Robot replay and task changes

- Check the actual URDF revision, gripper axes, base frames, tool centre point and joint units. Convert revolute joints to radians and prismatic offsets to metres. Use a continuous IK branch. Check forward kinematics, limits, speeds, support transitions, object clearance and self or inter-arm collisions along the path.
- A grasp transform can prescribe object motion during an ideal grasp. At release preserve position and velocity and let dynamics take over. Separate imposed motion from predicted motion. Joint feasibility alone gives no evidence of grip force, torque or hardware safety.
- For screw joints, verify handedness, number of starts, engagement and clearance. While engaged, axial travel is signed lead times unwrapped rotation divided by 2π. Preserve the cap angle when regrasping and lift freely only after disengagement.
- For a new task, compare the saved physical configuration with the frozen parent. Keep an explicit record of changed actions, supports, receivers or obstacles. Without independent measurements, report internal checks only.
