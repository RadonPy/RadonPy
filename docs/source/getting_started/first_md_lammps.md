# First short MD with LAMMPS

This example generates the [polyethylene cell](first_structure.md) locally, minimizes it, initializes velocities at 300 K, and runs 100 NVT steps at 0.5 fs. It checks that every box edge exceeds twice the 12 Å cutoff. The example uses one thread, one MPI rank and no GPU. With a standalone executable, pass `--mpi 0`. The short run checks the engine and output readers for this model. Use the [equilibration guide](../user_guide/equilibration.md) before estimating material properties.

- {download}`Structure helper <../../examples/getting_started/first_structure.py>`
- {download}`LAMMPS Python script <../../examples/getting_started/first_md_lammps.py>`
- {download}`LAMMPS Jupyter Notebook <../../examples/getting_started/first_md_lammps.ipynb>`

Put all three files in a fresh directory. Install [LAMMPS](../user_guide/lammps.md), check the selected binary with `-h` and set `LAMMPS_EXEC` before running the script or starting your notebook kernel. If your MPI build requires a launcher even for its help output, use `mpirun -n 1 lmp -h`.

```bash
LAMMPS_EXEC=lmp python first_md_lammps.py --output-dir runs
```

Alternatively pass `--solver-path` to the script. The notebook calls the same function from its working directory and uses the environment's executable.

```{literalinclude} ../../examples/getting_started/first_md_lammps.py
:language: python
```

Each run retains the input and topology, a thermo log (`radon_md.log`), trajectory dumps and final state (`radon_md_last.dump` and `radon_md_last.data`). Success requires engine exit zero, a complete NVT interval with finite temperature and energies, and finite final coordinates. Keep the work directory when diagnosing a failure. See the [AutoMD workflow](../user_guide/automd.md) for the research settings.

Both formats were tested on WSL2 Ubuntu 26.04.1 with Python 3.14.7 and LAMMPS 30 Sep 2026 Update 1, launched through Open MPI on one CPU rank.
