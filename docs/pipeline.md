# From a recording to a new interaction

For custom experiments, see [the agent workflow](agent-experiments.md) and `python -m openr2s lab --help`.

OpenR2S has two levels. The command line runs bounded experiments. The object recipes retain the project-specific observations, parameterizations and renderers that produced the original four demonstrations. Combining them for a new object takes modelling work.

## 1. State the claim before looking at the answer

Write down the initial state, allowed future inputs, observable, horizon, coordinate frame, units, control and failure condition. A robot pose or imposed bottle orientation can drive a prediction. A measured future liquid height or tissue sag belongs only in scoring. Label measured-position retargeting as replay.

Keep a whole interaction in one split. Group alternate camera views and transcodes together. The rolling example rejects byte-identical clips. It cannot detect a new encoding or crop of a known event. Freeze geometry, parameter choices and metrics before opening the held-out measurements. State when no independent test exists.

## 2. Inspect the data

For a first real test, copy [rolling.json](../examples/rolling.json) next to two videos. Trim at release, keep the camera still, and calibrate pixels per metre in the object's plane. Supply independently estimated initial speeds in m/s and use positive image X. The tracker requires one green component of at least 25 pixels per frame. Its HSV thresholds are in [roll.py](../openr2s/roll.py). Use 10 frames to 15 seconds per clip, increasing timestamps, a clear marker and a contact-free observation interval.

~~~bash
python -m openr2s fit data/rolling.json --out runs/toy
python -m openr2s verify runs/toy
~~~

Each CSV contains observed position, integrated position and a constant-speed control in metres. The fit minimizes equally weighted per-clip squared residuals after the initial sample, with bounded acceleration and decay. The law is a = max(0, a₀ − kx). It cannot identify a spring torque, static friction and transmission ratio independently. A poor baseline comparison is useful evidence against using this law.

## 3. Identity and public references

Start from [semantic.json](../examples/semantic.json). Supply local model views and the matching tokenizer, preprocessor and quantized ONNX files. [semvision.py](../toolbox/src/interaction/semvision.py) lists the accepted hashes and label vocabulary. This classifier has a limited set of object classes. Confirm the exact model and editable parts manually. The toy car uses a separate custom recipe.

~~~bash
python -m pip install -e '.[vision]'
python -m openr2s semantic data/semantic.json --out runs/identity
~~~

The example has network access disabled. Setting network to true in the standalone semantic input enables public product or literature queries through [semantics.py](../toolbox/src/interaction/semantics.py). The graph executor requires offline semantic plans. The lookup builds search terms from approved categories and product names. It does not send video frames. Check each title and URL yourself. A failed request, an empty result and a conflicting identification have different meanings.

Record value, unit, source, page or table, date, model match, uncertainty and intended use. Prefer direct measurements, then manufacturer documentation, then defensible ranges. A retail capacity gives no measurement of the current fill. A scale label gives no measurement of toy mass. Set an explicit stopping condition for insufficient evidence.

## 4. Build the asset

The car uses millimetre lofts and a separate SI collision model. The shared Blender builder creates the bottle, soft pack and plush. Manipulation exports use a 135 mm TCP for the specific V100 configuration. Supply a fresh physical model when the mechanism, contact patch, drive or support changes. Rendering materials are display settings.

| Source | Purpose |
| --- | --- |
| [Car](../recipes/objects/car) | Loft, wheels and joint pivots, rim tracking, identification, MJCF |
| [Shared objects](../recipes/objects/shared) | Label generation, bottle profile, paper pack, plush, optical measurements and recovery fits |
| [Manipulation](../recipes/objects/manipulation) | PiPER FK/IK, thread geometry, ramp, overlap, fluid transfer and stage rendering |
| [Tissue](../recipes/objects/tissue) | Discrete sheet solver, motion sampling, dual-view details and Blender baking |
| [Fluid](../rsi_fluid) | Sealed moving boundary, particle solver, mass checks and surface reconstruction |
| [Toolbox](../toolbox) | Semantic decisions, geometric and physical operators with typed input contracts |

## 5. Execute a tool graph

~~~bash
python -m openr2s catalog
python -m openr2s graph examples/mass.json --out runs/mass
python -m openr2s verify runs/mass
~~~

A plan is a JSON array. Each node has a unique id, an op and inputs. Read [the operation catalog](../toolbox/docs/toolbox_capabilities.json) for required units and constraints. Reference an upstream field with `{"$ref":"mass/mass_kg"}`. Reference a registered input with `{"$data":"calibration"}` when calling [executor.run](../openr2s/executor.py) from Python with an assets mapping. Use an Artifact handle for an existing file. The simple CLI accepts inline data and upstream references.

The executor creates a new directory, validates the graph and checks output receipts. Missing inputs and rejected candidates are recorded separately. Cyclic or unavailable prerequisites block downstream nodes. Other branches can complete. The CLI returns an error for an incomplete plan. Inspect results.json and each step's status.json. Use trusted plans and data in a controlled environment. A digest detects changes relative to a trusted manifest. It does not authenticate an untrusted project.

## 6. Compare and freeze

Use the same drive and backend across candidates. Vary one physical assumption at a time, include a null control and repeat at a finer timestep where relevant. Check the integration clock, finite state, contact timing, leakage, grip and robot limits before selecting a result. Inspect image reprojection errors in pixels separately from metric distances. Record rejected candidates and retain the original run.

For a new task, freeze the approved model, then change only the drive and explicitly declared environment. A single take without a matched new-action recording supports internal checks only. Keep raw clips, authorization records and third-party assets outside version control.

## 7. Present the result

The four chapters are real interaction, simulated environment, robot replay, and a new robot task. Render the last two from the same saved states you verified. The generic assembler accepts four prepared video files in that order. It does not create robot motion. The original renderer has additional requirements in [Reproduction](reproduction.md).
