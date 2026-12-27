# Release checklist

This is a private preparation copy. The steps below apply before publication.

## Rights and attribution

- [x] Apply [Apache-2.0](../LICENSE) to first-party software and align the two READMEs, package metadata and contribution terms.
- [ ] Confirm ownership, patent clearance and third-party attribution for the exact distribution. Review [asset permissions](../ASSETS.md) separately and check for any required upstream notices.
- [ ] Review the numeric observations including [rim tracks](../recipes/objects/car/rim.csv) in [the object recipes](../recipes/objects) and [pet596](../rsi_fluid/examples/pet596). The latter contains trajectory arrays, gauge readings and checksums. Obtain redistribution approval or replace them with cleared fixtures and update the affected tests.
- [ ] Review the use of product names, vehicle shape, label artwork, fonts and robot geometry. Record attribution and permission for every public image, video and downloadable model. Use only cleared sample media.
- [ ] Confirm dependency licenses and keep required notices with any distributed binaries. Follow the upstream terms for [MuJoCo](https://github.com/google-deepmind/mujoco), [Genesis](https://github.com/Genesis-Embodied-AI/Genesis), [Blender](https://www.blender.org/about/license/), [FFmpeg](https://ffmpeg.org/legal.html) and [PiPER](https://github.com/agilexrobotics/piper_ros). Review the model card and license for any vision weights supplied separately.
- [ ] Confirm the author list, citation and contact information before adding repository links or publication claims.

## Documentation images

The two READMEs use the [concept illustration](images/openr2s.png) and a workflow diagram in [Chinese](images/workflow-zh.svg) or [English](images/workflow-en.svg). The cover is generated concept art. The diagram illustrates the workflow. Review both separately from the code.

The [reproduction guide](reproduction.md) contains the following frames and plots. Check permissions before including them in a public distribution.

| Asset | Origin | Review before sharing |
| --- | --- | --- |
| [Car](images/car.jpg) | Original ramp film | Vehicle design and manipulator depiction |
| [Bottle](images/bottle.jpg) | Original open-pour film | Packaging artwork, product marks and manipulator depiction |
| [Tissue](images/tissue.jpg) | Final flexible-sheet film | Packaging artwork, product marks and manipulator depiction |
| [Shark](images/shark.jpg) | Original two-arm carry film | Plush design and manipulator depiction |
| [Chinese plot](images/controls-zh.svg) and [English plot](images/controls-en.svg) | Numeric outputs of the car and tissue experiments | Confirm permission for the underlying tracks |

The left panel uses (model − observed) × 236.90715480964266 pixels per projected wheelbase from evaluation/comparison.csv in the car run. The right panel uses sag_mm and zero_g_sag_mm in response.csv from the tissue run. The plots include the initial sample, which is excluded from the rolling error score.

## Reproducibility and privacy

1. Review both the source archive and the built wheel. Exclude captures, audio, background images, user paths, credentials, internal records, downloaded weights, robot descriptions and unapproved assets. Review Git history separately before sharing it.
2. Test the [Chinese](../README.md#快速开始) and [English](../README_EN.md#quickstart) quickstarts from a clean checkout. Run the CPU suite, then the native and solver tests on supported platforms. Record the versions used. Check the dependency resolution on each advertised Python version.
3. Follow the [reproduction guide](reproduction.md) for supported optional paths. Check controls, coordinate conventions, timestep sensitivity and file receipts. Distinguish external inputs from packaged examples.
4. Before advertising full film reproduction, run the private capture workflow with licensed inputs. Inspect the four chapters, frame counts and output geometry. Treat robot paths as simulation data.
5. Review outstanding limitations, get explicit approval for distribution and only then tag a release.
