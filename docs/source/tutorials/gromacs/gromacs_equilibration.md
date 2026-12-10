# GROMACS dynamics and equilibration

Build a neutral orthorhombic GAFF2_mod cell and run it with GROMACS 2026.4. The example uses mixed precision and thread-MPI on one CPU thread.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| equilibrate (PE): PARTIAL; additional (PE): PARTIAL; properties (PE): PARTIAL; resume (PE): NOT_RUN | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | equilibrate: Actual CPU minimization, NVT, NPT, native energy and compatible outputs; additional: Actual additional short NPT and compatible outputs; properties: Read and checked actual GROMACS thermodynamic and density records; resume: No safe interrupted checkpoint reenactment was performed. |

Smoke validation: equilibrate (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; additional (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; properties (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; resume (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: equilibrate (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; additional (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; properties (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; resume (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PE (`*CC*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/gromacs_equilibration.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/gromacs_equilibration.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Keep edges greater than twice the cutoff. Use `--stage equilibrate` to produce the native manifest, energies, trajectories and compatible data. Use `--stage additional --input-run <G01-run>` to create new sampling. For an interrupted native job, specify `--stage resume --resume-dir <original-run>/work --confirm-resume` and the original manifest basename. Resume changes the original native files deliberately.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python gromacs_equilibration.py --material PE --mode smoke --dry-run
python gromacs_equilibration.py --material PE --mode smoke
python gromacs_equilibration.py --material PE --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `equilibrate` minimizes and performs brief NVT and NPT with `C-rescale` and positive compressibility. `additional` and `properties` can consume a matching short run with corresponding diagnostics. |
| Scientific | Use matching S01 RESP templates, compatible Min/NVT/NPT preparation, EQ21step thermodynamic triplets and a production NPT sampling workflow; LAMMPS packing commands are not transferred. Use an explicit supported barostat, positive compressibility and portable interaction settings. `--stage properties` applies the actual trajectory/log analysis. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

For checkpoint restart use the same native input hash, original molecule, GPU selection and absolute work directory. Portable settings do not imply LAMMPS/GROMACS numerical identity. Never substitute MTK or NPH on this backend.

Continue with the [User Guide](../../user_guide/gromacs.md), {py:meth}`radonpy.sim.gromacs.Gromacs.run` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/gromacs_equilibration.py
:language: python
```
