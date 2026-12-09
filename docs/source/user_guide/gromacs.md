# GROMACS

The [GROMACS tutorials](../tutorials/gromacs/index.md) walk through compatible dynamics, restart inputs, cooling and native trajectory reruns.

GROMACS is a supported alternative MD backend for the workflows in the [backend support table](backend_support.md). The recommended version is 2026.4. Check whether the conditions in that table match your molecule and stages before migrating a workflow.

## Setup

Use the official [GROMACS 2026.4 installation guide](https://manual.gromacs.org/2026.4/install-guide/index.html). A mixed-precision, thread-MPI build is a suitable CPU starting point. A double-precision build (`GMX_DOUBLE`) and an external MPI build (`GMX_MPI`, typically `gmx_mpi`) are distinct configurations. The smoke test below uses a mixed-precision thread-MPI executable and CPU execution. Set `GROMACS_EXEC`, or pass `solver_path`. The default command is `gmx`. Check the version and build features with `gmx --version`.

Start with `omp=1, mpi=0, gpu=0`. Use a compatible external MPI launcher and MPI-enabled executable if you request external ranks. The adapter supports zero or one GPU. Select an executable with the corresponding GPU support before requesting one. Psi4 is needed only when using QM upstream.

## Prepare a compatible model and stages

{py:func}`radonpy.sim.gromacs.validate_molecule` checks a periodic, charge-neutral, orthorhombic GAFF, GAFF2 or GAFF2_mod model. Supply finite coordinates, masses, Lennard-Jones parameters and charges, with harmonic bonds and angles, Fourier torsions and supported CVFF impropers. Remove unresolved linker/isotope-labelled hydrogens through chain termination before packing. Reactive atoms and CMAP are outside this adapter. The box must exceed twice the cutoff along each axis throughout the workflow.

Minimize with `cg` or `sd`. Supported dynamics ensembles are NVE, NVT and NPT. Choose `Nose-Hoover`, `csvr` or `Langevin` for the supported thermostatted stage combinations. The adapter emits the corresponding integrator or coupling options. For NPT, set `barostat="C-rescale"` or `barostat="Parrinello-Rahman"` explicitly. Uncoupled anisotropic control requires Parrinello–Rahman and one common pressure-damping time. Supply positive compressibility in bar⁻¹ (adapter fallback `4.5e-5`). Choose compressibility appropriate for the model. Pressure ramps, MTK, NPH, `nve/limit`, raw LAMMPS commands and unsupported thermostat and constraint combinations need a different workflow.

The default interaction profile approximates RadonPy's LAMMPS settings using GROMACS options. The optional `portable` profile chooses shared interaction settings such as switch and nonbonded conventions for comparison. Use comparable run settings and check energies and properties independently. The portable profile does not establish numerical equivalence.

## Run a short check

Download [first_structure.py](../getting_started/first_structure.md) into your working directory using the download link on that page. Run the following from that directory after setting `GROMACS_EXEC`. The example generates a neutral GAFF2 polyethylene cell and runs minimization and NVT. It confirms the backend configuration, native energy output and finite final coordinates.

This example passed on WSL2 Ubuntu 26.04.1 with Python 3.14.7 and GROMACS 2026.4 in mixed precision with thread-MPI. The executable had CUDA support and the run used CPU only.

```python
import numpy as np
from first_structure import build_cell, new_run, validate_cell
from radonpy.sim import gromacs, md

run = new_run("runs", "gromacs-smoke")
molecule = build_cell()
gromacs.validate_molecule(molecule)
cutoff = 12.0
if not (validate_cell(molecule) > 2 * cutoff).all():
    raise RuntimeError("Box lengths must exceed twice the cutoff.")

workflow = md.MD(
    mol=molecule, cutoff_out=cutoff, set_init_velocity=300.0,
    thermo_freq=10, dump_freq=10,
)
workflow.add_min(min_style="cg", maxiter=500, maxeval=5000)
workflow.add_md("nvt", 100, time_step=0.5, thermostat="csvr",
                t_start=300.0, t_stop=300.0)
backend = md.MD_solver(md_solver="gromacs", work_dir=str(run))
final = backend.run(workflow, mol=molecule, omp=1, mpi=0, gpu=0)
if not np.isfinite(final.GetConformer().GetPositions()).all():
    raise RuntimeError("Non-finite final coordinates.")
if not any(path.stat().st_size for path in run.rglob("*.edr")):
    raise RuntimeError("Missing native energy output.")
print(run)
```

## Inspect and continue a run

Retain the generated topology (`.top`), parameter files (`.mdp`), input (`.tpr`), energy (`.edr`), trajectories (`.trr` or `.xtc`), checkpoints (`.cpt`) and JSON manifest. Match them to the same input snapshot. Use {py:meth}`radonpy.sim.gromacs.Gromacs.run` with `resume=True`, the manifest and the original compatible molecule. The wrapper applies the final state to a molecule and checks that stored run inputs match. Native GROMACS files preserve engine-specific details. Compatibility outputs in RadonPy real units support the corresponding RadonPy readers. Retain the native files for diagnosis and restart.

EQ and Tg have conditional GROMACS paths, and solubility uses a native rerun path. LAMMPS-specific thermal-conductivity presets and automatic electric-field ramp tuning require LAMMPS. Constant and cosine fields and some deformation modes are available at the lower level. Check the [support table](backend_support.md) and [known limitations](../known_limitations.md) before reusing an AutoMD script.
