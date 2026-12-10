# Mixtures and solutions

Pack PS (`*CC(c1ccccc1)*`) with PE (`*CC*`) as a polymer blend, or select `--second toluene` for a small-molecule solvent. The force field must cover both components.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| pack (PS): PASS | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | pack: PS/PE blend, component counts, mass fractions and periodic geometry |

Smoke validation: pack (PS): execution=PASS, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.

Scientific validation: pack (PS): execution=NOT_RUN, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/mixtures_and_solutions.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/mixtures_and_solutions.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Specify `--second-count` to change the molecule-count ratio. Compare that ratio to the mass fractions calculated from molecular weights. Inspect periodic minimum-image spacing and actual fragments. Packing a cell does not establish phase equilibrium or miscibility.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python mixtures_and_solutions.py --material PS --mode smoke --dry-run
python mixtures_and_solutions.py --material PS --mode smoke
python mixtures_and_solutions.py --material PS --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `pack` uses two copies of each component by default, small chains and 0.035 g/cm³ initial packing density. |
| Scientific | `pack` targets roughly 1,000 atoms per polymer chain and five molecules per component by default, at 0.05 g/cm³ initial packing density. Actual density depends on packing and subsequent equilibration. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Check GAFF2_mod types, total charge and box dimensions before exporting. For GROMACS, all cell edges must exceed twice the cutoff and the model must match its supported force-field constraints.

Continue with the [User Guide](../../user_guide/simulation_cells.md), {py:func}`radonpy.core.poly.amorphous_mixture_cell` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/mixtures_and_solutions.py
:language: python
```
