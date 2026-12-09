# Run, inspect and reuse tutorial outputs

Download a script, its notebook, the material definitions and the listed helpers into one fresh directory. Use the [installation guide](../installation.md) to select a runtime. Set `MPLBACKEND=Agg` for a headless shell if necessary. The notebook uses the same functions and defaults as the CLI. RDKit and Matplotlib provide local illustrations. Optional three-dimensional viewers, such as py3Dmol in the scientific environment, are not required for execution.

```bash
python equilibration.py --material PS --mode smoke --dry-run
python equilibration.py --material PS --mode smoke
python equilibration.py --material PS --mode scientific --dry-run
```

1. Confirm scope and dependencies with `--dry-run`. Smoke is a short diagnostic path. Scientific uses the documented research protocol and can require a batch job.
2. Generate matching S01 templates before Scientific S02/G01. A Smoke Gasteiger cell cannot serve as a Scientific RESP input. For production properties, match the material, mode and backend, and satisfy the equilibrium gate where required.
3. Pass the directory containing `run_manifest.json` through `--input-run`. Files are read by role with hash validation. A structure JSON alone does not substitute for a trajectory, native checkpoint or temperature/volume history.
4. Inspect `work/` for actual engine files, `save/` for molecular JSON, and `analyze/` for tables and plots. The manifest records settings, diagnostics, model and artifact paths. Retain files with the run that generated them.
5. Use the original, unchanged inputs for a native checkpoint resume. To change conditions, create a new run with the applicable saved structure. Make a fresh checkout-external working directory, especially when Psi4 may write profiling files.

Scientific runs have not been validated at production length. Keep engine build, precision, MPI/GPU choices, seed, analysis bounds and the input source revision alongside results. Distribute only reviewed lightweight results through the [reference results contract](reference_results.md).

## Input validation and optional 3D view

Download `tutorial_status.json` alongside the shared helper and material recipes. The CLI and notebook report validation status by stage, material and mode. Exact upstream source and version, producing stage, and artifact size and hash are checked before reuse.

For AutoMD copy-resume, supply `--resume-from .../work/<DBID>` and explicitly select `--mode scientific --launch` for one matching material. The saved EQ state and stage evidence must match the original backend, recipe and source. Native GROMACS checkpoint continuation still requires the original working paths.

The optional 3D notebook cell loads verified local molecular coordinates. To enable it, install the viewer into the active kernel environment:

```bash
conda activate <radonpy-runtime-env>
conda install -c conda-forge py3dmol
```

The cell shows stored coordinates, with no periodic images or box outline, and applies a 2,000-atom display guard. Browser JavaScript support determines whether the viewer can render. The calculation and Sphinx build use the existing dependencies.