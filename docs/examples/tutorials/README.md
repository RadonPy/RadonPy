# Tutorial source files

Use Python 3.9 or later with the RadonPy scientific environment on Linux or WSL2. Save the selected script and notebook with tutorial_common.py, materials.json, tutorial_status.json and the additional helpers listed on the corresponding guide page. Run calculations from a fresh working directory outside the source checkout.

```sh
python polymer_architectures.py --help
python equilibration.py --material PS --mode smoke --dry-run
python equilibration.py --material PS --mode smoke
```

The Notebook imports the same calculation function as the CLI. Preview the plan before setting execute_now and supplying the upstream run. See the [tutorial catalog](../../source/tutorials/index.md), [local workflow](../../source/tutorials/workflow.md) and [artifact contract](../../phase3_2/ARTIFACT_CONTRACT.md).

Full-length Scientific execution and quantitative scientific validation are deferred to Phase 5 along with optional reference results. Smoke scope and prerequisites are listed on each tutorial page.
