# Getting Started examples

Use an environment with RadonPy 1.0b2 and its standard dependencies. Keep the scripts beside their notebooks in a fresh working directory. Start Python or the Jupyter kernel there. Each call creates a unique subdirectory under the selected output parent.

```bash
python first_structure.py --output-dir runs
LAMMPS_EXEC=lmp python first_md_lammps.py --output-dir runs
```

Use `--help` for each script. For LAMMPS, set `LAMMPS_EXEC` before starting a notebook kernel or pass `--solver-path` to the CLI. The example uses one MPI rank by default. The CLI also accepts `--mpi 0` for a standalone executable. These examples check setup, geometry and output. See the [research protocol](../../source/user_guide/automd.md) before calculating properties.
