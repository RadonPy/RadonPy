# Static and driven dielectric response

Analyze PMMA equilibrium fluctuations, then drive a separate cell with an alternating electric field to inspect displacement and polarization.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| static (PMMA): PARTIAL; field (PMMA): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | static: Finite static dipole-fluctuation diagnostic on a matched PMMA trajectory; field: Actual NPT cosine-field response with finite dipole and volume records |

Smoke validation: static (PMMA): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; field (PMMA): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: static (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; field (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PMMA (`*CC(C)(C(=O)OC)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/dielectric_response.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/dielectric_response.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Generate matching S02/S01 output; static also accepts G01. Run `--stage static --input-run <production-run>` for the trajectory analysis and `--stage field --input-run <LAMMPS-run>` for field response. `--optical-run <S06-index-run>` supplies optional optical correction from the same material and mode.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python dielectric_response.py --material PMMA --mode smoke --dry-run
python dielectric_response.py --material PMMA --mode smoke --input-run /path/to/upstream-run
python dielectric_response.py --material PMMA --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `static` uses matched short trajectory and charges. `field` uses 200 steps with a 0.001 V/Å diagnostic amplitude and reports finite polarization samples, with no fitted loss. |
| Scientific | `field` uses the AutoMD baseline (10 GHz, z, NPT, ten periods ≈ 1 ns), an automatic amplitude ramp at 2e-7 V/Å/fs unless overridden, and an actual sampled fit window. Inspect real and imaginary parts, loss tangent, r2, rmspe and fit sign conventions. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Use `--optical-run` only for Scientific field fits. The input must provide a positive static refractive index from S06/static or S06/index with qualified production density lineage. The real-permittivity correction uses the dimensionless term `n² − 1`. The loss fit and sign conventions remain under scientific review.

Check linear response, temperature, volume and complete periods. A shorter trace may not support a loss fit. GROMACS accepts lower-level constant/cosine fields but not the automatic tuning ramp.

Continue with the [User Guide](../../user_guide/properties/dielectric.md), {py:class}`radonpy.sim.preset.ef_dp.further_Additional` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/dielectric_response.py
:language: python
```
