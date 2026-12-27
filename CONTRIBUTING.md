# Contributing

## License and provenance

Unless explicitly stated otherwise, code intentionally submitted for inclusion in OpenR2S is offered under the [Apache License 2.0](LICENSE), in accordance with Section 5. Confirm that you have permission to submit the code, including any necessary employer authorization. Identify third-party code and keep its required notices.

For data, illustrations and models, document the source, permissions and intended distribution. See [asset scope](ASSETS.md) before adding new material.

## Reproducible changes

Keep test inputs small and redistributable. Use one physical event per group, keep duplicate views together and separate fitting from scoring. State units, frame convention, permitted inputs and the observable. Add a negative control and a repeatable test for changes to contact, deformation or fluid dynamics. Preserve failed runs outside version control.

Run `python -m unittest -v tests.test_pipeline rsi_fluid.tests` before review. Report Python, solver version, backend, sampling rate and whether the measurements are synthetic, fitted or held out. Do not commit original footage, local robot files, credentials, large checkpoints or external code without provenance and distribution rights.
