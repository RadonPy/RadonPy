# Batch workflows with AutoMD

Plan the original AutoMD stages for PE, PS and PMMA in isolated per-material run directories. Keep one DBID per run and preserve input identifiers.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| batch (PS): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | batch: All three materials planned for LAMMPS and GROMACS; Scientific dry-run launches no stages |

Smoke validation: batch (PS): execution=PARTIAL, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.

Scientific validation: batch (PS): execution=NOT_RUN, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/automated_workflows.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/automated_workflows.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Use `--automd-dir <repo>/AutoMD_scripts --all-materials` to validate existing scripts and write the plan. AutoMD performs QM, EQ, additional EQ if the gate fails, then eligible property stages. Read `check_eq`, `do_TC` and `check_tc`; an exit code of zero is insufficient for a skipped stage. Keep monomer/terminus templates in matching shared directories.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python automated_workflows.py --material PS --mode smoke --dry-run --automd-dir /path/to/RadonPy/AutoMD_scripts
python automated_workflows.py --material PS --mode smoke --automd-dir /path/to/RadonPy/AutoMD_scripts
python automated_workflows.py --material PS --mode scientific --dry-run --automd-dir /path/to/RadonPy/AutoMD_scripts
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `batch` uses an executable plan only. It never launches an unshortened AutoMD stage in Smoke. |
| Scientific | `batch --mode scientific --launch` calls the original scripts as argument arrays, with explicit resource and backend environment. `--resume-from` copies a matching previous DBID work directory before retrying eligible stages. GROMACS excludes the LAMMPS-only TC and driven dielectric AutoMD scripts. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

For copy-resume, pass the old `.../work/<DBID>` directory to `--resume-from` with `--mode scientific --launch` and a single material. Material recipe, source/version and selected backend must match. The runner checks the stage log, trajectory, topology, latest EQ snapshot and CSV. It copies the DBID into the new run and updates the copied CSV identifier. Check the batch report for the actual stage outcomes. GROMACS native checkpoint continuation uses its separate original-path workflow.

Quote SMILES when copying a command into a shell. The runner sets environment strings directly. Original AutoMD chain-building and SP stages have their own resource settings, including fixed inner MPI counts. Inspect those settings before launching on a constrained allocation. Do not force downstream stages after a failed gate. Return to the detailed tutorial for stage-specific diagnosis.

Continue with the [User Guide](../../user_guide/automd.md), {py:class}`radonpy.sim.helper.IO_Helper` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/automated_workflows.py
:language: python
```
