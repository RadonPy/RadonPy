# Conformer search and RESP charges

Prepare a repeat unit and a methyl terminus for S02 or G01. PS is the example; `--material PE` and `--material PMMA` use the same workflow.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| resp (PE): PASS | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | resp: Actual PE conformer search, optimized terminus and two-stage RESP charges |

Smoke validation: resp (PE): execution=PASS, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: resp (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/qm_preparation.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/qm_preparation.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Check neutral charge and singlet multiplicity for these templates. First optimize a selected repeat conformer; use that geometry with `opt=False` for the repeat's RESP. Optimize the terminal template before fitting. Save `save/monomer1.json`, `save/ter1.json` and the QM settings. Retain local quantum logs and supply the directory containing `run_manifest.json` to the next lesson.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python qm_preparation.py --material PS --mode smoke --dry-run
python qm_preparation.py --material PS --mode smoke
python qm_preparation.py --material PS --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `resp` requests three initial conformers, one HF/STO-3G optimization and HF/6-31G(d) fitting. Use PE for a smaller diagnostic. Neither an import nor an unrelated HF calculation establishes successful RESP. |
| Scientific | `resp` uses 1,000 conformer attempts, up to four DFT candidates, GAFF2_mod MM preparation and wb97m-d3bj/6-31G(d,p). RESP is HF/6-31G(d), with method-specific basis overrides in the current API. LAMMPS is required for MM in this research path. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Confirm electronic state and actual finite charges, and investigate dependencies or convergence using the stage-specific logs. No zero-charge or Gasteiger fallback is used for RESP.

Continue with the [User Guide](../../user_guide/molecular_preparation.md), {py:func}`radonpy.sim.qm.assign_charges` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/qm_preparation.py
:language: python
```
