import numpy as np
import pytest

from radonpy.core import poly
from radonpy.sim import lammps
from radonpy.sim.preset import tc


@pytest.mark.engines
@pytest.mark.parametrize('preset,flux', [(tc.NEMD_MP, ['v_heatflux']),
                                       (tc.NEMD_Langevin, ['v_heatfin', 'v_heatfout'])])
def test_nemd_log_smoke(molecule, lammps_exec, tmp_path, seeded_random, preset, flux):
    cell = poly.amorphous_cell(molecule, 24, density=.12)
    job = preset(cell, work_dir=str(tmp_path), solver_path=lammps_exec)
    job.make_lammps_input(step=2000, time_step=.1, rep=2)
    solver = lammps.LAMMPS(work_dir=str(tmp_path), solver_path=lammps_exec, check_lammps_package=False)
    completed = solver.exec(input_file=job.in_file, omp=0, mpi=0)
    native_log = tmp_path/job.log_file
    logs = native_log.read_text(errors='replace') if native_log.exists() else ''
    assert completed.returncode == 0, completed.stdout + completed.stderr + logs[-8000:]
    frame = job.analyze().dfs[-1]
    assert len(frame) >= 2
    assert np.isfinite(frame[['Temp', *flux]].to_numpy()).all()

