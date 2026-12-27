# Working in OpenR2S

For real-to-simulation studies, use the [OpenR2S skill](.agents/skills/openr2s/SKILL.md). The [Chinese](openr2s/prompts/zh.md) and [English](openr2s/prompts/en.md) prompts are editable task briefs. Use the user's actual data and scope. Skip the study workflow for ordinary code or documentation edits.

Run commands from the checkout root with Python 3.11 or later. See [the pipeline guide](docs/pipeline.md) for observation and graph contracts and [the reproduction guide](docs/reproduction.md) for optional solvers. Keep capture-specific observations in adapters and recipes. Keep original footage, private records, model weights and robot descriptions outside source control.

For code changes, run `python -m unittest -v tests.test_pipeline rsi_fluid.tests` and exercise the changed entry point. For the native sheet or incline recipes, use `OPENR2S_EXTENDED=1 python -m unittest -v tests.test_recipes` with a C11 compiler and the rigid extra. Report any checks you could not run.
