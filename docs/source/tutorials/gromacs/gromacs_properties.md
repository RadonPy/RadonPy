# Glass transition and solubility with GROMACS

Run independent native Tg and SP lessons from G01. Use PS for a research SP workflow and PMMA for Tg; PE is the small default diagnostic input.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| sp (PE): FAIL; tg (PE): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | sp: Native total and fragment decomposition completed; tg: Actual short GROMACS cooling on a matching periodic PE cell |

Smoke validation: sp (PE): execution=FAIL, science=NOT_RUN, reference=NOT_AVAILABLE; tg (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: sp (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; tg (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PE (`*CC*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/gromacs_properties.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/gromacs_properties.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`
- {download}`glass_transition.py <../../../examples/tutorials/glass_transition.py>`
- {download}`solubility_parameters.py <../../../examples/tutorials/solubility_parameters.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Prepare `gromacs_equilibration.py --material <same-material>` in the same mode. Pass its run directory to either `--stage sp` or `--stage tg`. The native energy rerun needs the matched XTC, topology and orthorhombic frame boxes, not just a saved molecule.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python gromacs_properties.py --material PE --mode smoke --dry-run
python gromacs_properties.py --material PE --mode smoke --input-run /path/to/upstream-run
python gromacs_properties.py --material PE --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `sp` attempts native decomposition on short production frames; `tg` uses only the 300–320 K cooling trace. Successful short Min/NVT/NPT alone does not test either property. |
| Scientific | `sp` calls native rerun without LAMMPS TALLY. The 31-molecule sample and full-molecule normalization still apply. `tg` shares the S04 schedule including fixed equilibration, performs compatible cooling and reports its own fit. Preserve a supported explicit barostat with positive compressibility. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

**Observed limitation.** The short PE native rerun completed and produced nonfinite electrostatic SP components, so the full component analysis remains FAIL.

If a rerun produces too few records or nonfinite components, inspect native trajectories and frame volumes. Do not silently change negative energy contributions or compare results to a nonexistent reference.

Continue with the [User Guide](../../user_guide/backend_support.md), {py:meth}`radonpy.sim.preset.sp.Rerun.exec_gromacs` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/gromacs_properties.py
:language: python
```
