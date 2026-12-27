# Capability retention and visual regression checks

The V7 branch keeps the original 66 operations, legacy film recipes and four numerical fits. It adds four host operations for the agent. Existing film commands keep their original renderer. Use the production entry point below to preserve Blender materials.

| Operation | Required inputs | Output |
| --- | --- | --- |
| plush_fem | mesh, original, device | Seven fresh Genesis FEM trajectories, bound lattice, editable Blender scene, cache_dir |
| fidelity_render | obj, source, frames | Sealed PNG sequence, camera or scene identity, state provenance, elapsed time |
| fidelity_compare | baseline, candidate, reference | Per-frame errors, solver check, decision and a verified selected_dir |
| fidelity_trial | baseline, reference, obj, source, frames | Render plus comparison. On render failure retain the approved version and record failure.json |

Use only trusted local Blender files and trusted host tool installations. Inputs use metres in the FEM mesh, mm in the shark recipe and zero-based frame indices for both. The external solver, captures, asset files, URDFs and caches are excluded from the distribution. For production rendering supply Blender 4.5 LTS on PATH or set OPENR2S_BLENDER. The shark recipe also uses SciPy in the host Python environment. Set the device to cpu or to an allocated physical CUDA index 2 or 3. The CPU preview requires Linux and a C11 compiler.

## Shark replay

For an independent gravity release with volume FEM and two support conditions, see [Shark support](shark-support.md).

```bash
python -m openr2s fits --out runs/states
python -m openr2s render shark runs/states --purpose preview --frames 0 88 125 --out runs/draft
python -m openr2s render shark runs/states --frames 0 88 125 --out runs/approved
python -m openr2s compare runs/approved runs/draft --reference runs/approved --out runs/control
python -m openr2s verify runs/control/selected
```

Choose and review the approved render once. The control intentionally tries to promote a preview and must retain the approved render. The default final path always uses Cycles with at least 12 samples. The preview path reuses the V6 CPU rasterizer. Both sample the same shape keys, camera, 30 Hz clock and release states. Six panels use the existing geometry nodes for pile in Cycles. A display camera, hand-designed profile and single recovery mode do not establish calibrated geometry or general soft contact. The support pose and tail mode are unchanged.

For a movie, render consecutive frames and assemble verified chunks. The command below takes a sequence of 30 Hz samples without inserting frames. The encoder needs FFmpeg with libx264.

```bash
python -m openr2s render shark runs/states --device 2 --size 800 512 --frames $(seq 0 79) --out runs/first
python -m openr2s render shark runs/states --device 3 --size 800 512 --frames $(seq 80 159) --out runs/second
python -m recipes.fidelity_movie runs/first runs/second --out runs/movie
python -m openr2s verify runs/movie
```

For other self-contained animated assets, use `python -m openr2s render scene asset.blend --frames 0 1 --out runs/scene`. This uses the baked animation and its camera. The scene adapter makes no material recovery or physics claim. It expects frame 1 to correspond to the first requested index 0.

## Original V2 pendant

Use an external V2 checkout and its installed Genesis 1.6 environment. Fresh solves require the matching original Blender file, signed mesh inventory, existing V2 GPU lock, Blender in the solver environment and an allocated GPU. The adapter writes files under a new destination. Cached rendering only needs the animation, binding, their digests and Blender.

```bash
export OPENR2S_V2=/path/to/v2
export OPENR2S_V2_PYTHON=/path/to/genesis-env/bin/python
base="$OPENR2S_V2/runs/plush_015"
python -m openr2s render plush "$base/movie" --device 3 --frames 25 73 122 167 200 --out runs/approved-plush
python -m openr2s fem "$base/c5.0" "$OPENR2S_V2/runs/study_014/studio/plush.blend" --device 2 --out runs/fem
python -m openr2s render plush runs/fem --device 3 --frames 25 73 122 167 200 --out runs/new-plush
python -m openr2s compare runs/approved-plush runs/new-plush --reference runs/approved-plush --old-cache "$base/balance76" --new-cache runs/fem/final --out runs/check
```

Use the solver cache whose seal digest matches the source field in the corresponding skin/skin.json. The example movie uses balance76. Five 49-frame segments at 24 Hz correspond to C01, C02, C05, C06 and C08. The solver uses 7,680 steps/s and 120 Hz node samples. The negative controls are empty and slip. The adapter checks the source mesh, solver tests, binding and animation. Applying these drives or mesh to a different object requires a separate adapter.

## Agent trials

Use [the graph example](../examples/plush_trial.json). Give the host a private asset registry such as the following. Relative paths resolve against the registry directory. Keep host configuration outside the plan.

```json
{
  "mesh": "/path/to/v2/runs/plush_015/c5.0",
  "original": "/path/to/v2/runs/study_014/studio/plush.blend",
  "approved": "/path/to/runs/approved-plush",
  "old_cache": "/path/to/v2/runs/plush_015/balance76"
}
```

```bash
python -m openr2s graph examples/plush_trial.json --assets private/assets.json --out runs/trial
python -m openr2s verify runs/trial
```

A graph node that completes a comparison may select either version. Check decision.json and use `{"$ref":"evaluate/selected_dir"}` for downstream work. Never use the raw candidate by default. No mutable baseline pointer is overwritten. A blocked upstream solve prevents promotion. Missing or damaged baseline evidence stops the check.

The initial engineering limits allow at most 0.25 additional mean absolute RGB levels and 1.0 additional mean absolute Sobel gradient level on **each** frame. An FEM rerun must pass all seven checks and stay within 0.05 mm maximum node drift and 0.01 mm additional peak action RMS transfer error. These defaults were set during integration on this fixture. They measure reproducibility against an approved render. They have no statistical calibration for real-world accuracy. Elapsed seconds include setup and are reported separately. Revalidate the thresholds on new hardware or new assets. A calibrated comparison to real footage requires its own camera, masks, occlusion policy and independent scoring.
