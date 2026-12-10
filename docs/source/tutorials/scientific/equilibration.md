# Standard equilibration and equilibrium properties

Build, cap and type PE, PS or PMMA, then compare the short dynamics workflow with the AutoMD equilibrium protocol.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| equilibrate (PS): PARTIAL; additional (PS): PARTIAL; properties (PS): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | equilibrate: CPU minimization, short NVT and NPT; finite thermodynamic frames; additional: Fresh 200-step CPU NPT with the matching saved snapshot; properties: Checked real saved density/temperature/energy records |

Smoke validation: equilibrate (PS): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; additional (PS): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; properties (PS): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: equilibrate (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; additional (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; properties (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/equilibration.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/equilibration.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. For Scientific mode, generate the matching `qm_preparation.py --material PS --mode scientific --stage resp` run and pass `--input-run <S01-run>`. Use `--stage additional --input-run <S02-run>` for further relaxation and `--stage properties --input-run <production-run>` to analyze compatible logs and trajectories. Keep production density, temperature, volume, sampling stride and charge data together.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python equilibration.py --material PS --mode smoke --dry-run
python equilibration.py --material PS --mode smoke
python equilibration.py --material PS --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `equilibrate` minimizes then runs 100 NVT and 100 NPT steps at 0.5 fs. `additional` performs 200 NPT steps. The short path reports finite thermo and density history only. |
| Scientific | `equilibrate` uses 300 K and 1 atm, the 0.8 g/cm³ packing target, the seven EQ21step triplets at 1 fs, 600 K maximum temperature, 50,000 atm pressure scale and `eq_step=5` (five million steps). `additional` uses the `Additional` preset. `properties` reads the actual production window, with `--analysis-init` to adjust record bounds. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Check trajectory, finite density and the convergence table. Heat capacities, compressibility, bulk moduli, expansion, gyration and dielectric response require appropriate sampling and units. Passing `check_eq()` is a workflow gate, not scientific validation.

Continue with the [User Guide](../../user_guide/equilibration.md), {py:class}`radonpy.sim.preset.eq.EQ21step` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/equilibration.py
:language: python
```
