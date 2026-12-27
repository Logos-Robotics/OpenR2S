# Inputs

- `mass.json` is a self-contained graph. The two non-overlapping blocks have a combined mass of 0.060 kg.
- `rolling.json` is a template. Supply two different recordings alongside it, adjust the scale and independently measured speeds, and keep the camera fixed. Positive X points right. Trim at release, before any impact.
- `semantic.json` expects local weights and a modelling clip. A withheld clip ID must not appear in the videos map. Check the allowed labels, model revision and file hashes in `toolbox/src/interaction/semvision.py`. Network access is off.
- The sealed-vessel example at `rsi_fluid/examples/column` contains a synthetic motion and sparse level readings. Its labels test interfaces and cannot calibrate physical water.

Run all commands from the repository root. See [the pipeline guide](../docs/pipeline.md).
