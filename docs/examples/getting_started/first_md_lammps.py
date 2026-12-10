"""Minimize a polyethylene cell and run a short LAMMPS NVT smoke test."""

import argparse

from first_structure import build_cell, new_run, validate_cell

STEPS = 100
TIMESTEP = 0.5
TEMPERATURE = 300.0
CUTOFF = 12.0


def run_lammps(output_dir="runs", solver_path=None, mpi=1):
    """Run LAMMPS and verify the thermodynamic log and final state."""
    import numpy as np
    from radonpy.sim import lammps, md

    run = new_run(output_dir, "first-md-lammps")
    molecule = build_cell()
    if (validate_cell(molecule) <= 2 * CUTOFF).any():
        raise RuntimeError("Every box length must be greater than twice the cutoff.")
    workflow = md.MD(
        mol=molecule, cutoff_out=CUTOFF, set_init_velocity=TEMPERATURE,
        thermo_freq=10, dump_freq=10, log_append=False,
    )
    workflow.add_min(min_style="cg", maxiter=500, maxeval=5000)
    workflow.add_md("nvt", STEPS, time_step=TIMESTEP, t_start=TEMPERATURE, t_stop=TEMPERATURE)
    engine = md.MD_solver(md_solver="lammps", solver_path=solver_path, work_dir=str(run))
    engine.make_dat(molecule, file_name=workflow.dat_file)
    engine.make_input(workflow)
    process = engine.exec(omp=1, mpi=mpi, gpu=0)
    if process.returncode != 0:
        raise RuntimeError(f"LAMMPS exited with code {process.returncode}; see {run}")
    blocks = lammps.Analyze(log_file=str(run / workflow.log_file)).dfs
    if not blocks or blocks[-1].empty:
        raise RuntimeError("No production thermodynamic block in the engine log.")
    thermo = blocks[-1]
    if (len(thermo) < 2 or thermo.index.name != "Step"
            or thermo.index[-1] - thermo.index[0] < STEPS):
        raise RuntimeError("The thermodynamic log does not cover the requested MD interval.")
    if not np.isfinite(thermo[["Temp", "TotEng", "PotEng"]].to_numpy()).all():
        raise RuntimeError("The temperature or energy in the log is non-finite.")
    coords, _, _, _, _ = engine.read_traj_simple(str(run / workflow.outstr))
    if coords.shape != (molecule.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        raise RuntimeError("Incomplete or non-finite final coordinates.")
    print(f"LAMMPS completed {STEPS} steps; checked log and final coordinates in {run}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs", help="Parent for a new run directory")
    parser.add_argument("--solver-path", help="LAMMPS executable; otherwise use LAMMPS_EXEC")
    parser.add_argument("--mpi", type=int, choices=(0, 1), default=1,
                        help="Launch one MPI rank (default), or use 0 for a standalone executable")
    args = parser.parse_args()
    run_lammps(args.output_dir, solver_path=args.solver_path, mpi=args.mpi)


if __name__ == "__main__":
    main()
