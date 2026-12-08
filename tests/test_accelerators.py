import re
import shutil
import subprocess

import numpy as np
import pytest

from radonpy.core import calc, utils
from radonpy.sim import gromacs, lammps, md
from radonpy.sim.md_wrapper import MD_analyzer

pytestmark = pytest.mark.engines

LJ_INPUT = """units lj
atom_style atomic
boundary p p p
region box block 0 10 0 10 0 10
create_box 1 box
create_atoms 1 single 4 5 5
create_atoms 1 single 5.2 5 5
mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
neighbor 0.3 bin
thermo 1
thermo_style custom step atoms pe ke etotal temp
thermo_modify norm no
{workflow}
write_dump all custom final.dump id x y z xu yu zu vx vy vz fx fy fz modify sort id format float %.15g
"""


def error_stats(reference, observed, threshold):
    delta = np.abs(reference-observed)
    return dict(maximum=float(delta.max()), rmse=float(np.sqrt(np.mean(delta**2))),
                outside=int(np.count_nonzero(delta > threshold)))


def run_lj(work, executable, backend, steps):
    work.mkdir()
    solver = lammps.LAMMPS(work_dir=str(work), solver_path=executable)
    settings = dict(input_file='system.in', output_file='console.log', mpi=0)
    if backend == 'gpu':
        settings.update(gpu=1, kokkos='off')
    elif backend == 'kokkos-cuda':
        settings.update(gpu=1, kokkos='on')
    elif backend == 'kokkos-omp':
        settings.update(omp=2, kokkos='on')
    settings['kokkos'] = settings.get('kokkos', 'off')
    workflow = 'run 0' if steps == 0 else ('velocity all set 0.0 0.01 0.0\n'
                                          'fix motion all nve\ntimestep 0.001\nrun 100')
    (work/'system.in').write_text(LJ_INPUT.format(workflow=workflow))
    command = solver.exec(return_cmd=True, **settings)
    result = solver.exec(**settings)
    log = (work/'console.log').read_text(errors='replace')
    if backend == 'kokkos-omp' and result.returncode:
        if 'compiled with GPU-enabled backend but no GPUs are requested' in log:
            pytest.skip('This CUDA-enabled KOKKOS binary requires a GPU; supply a CPU OpenMP build')
    assert result.returncode == 0, result.stdout + result.stderr + log
    if backend == 'gpu':
        assert '-sf gpu' in command and '-sf kk' not in command
        assert re.search(r'(?i)GPU package|GPU acceleration|GPU Time Info', log)
    if backend.startswith('kokkos'):
        assert '-sf kk' in command and 'gpu/aware off' in command
        assert re.search(r'KOKKOS mode(?: with [^\n]+)? is enabled', log)
        if backend.endswith('cuda'):
            assert re.search(r'(?i)(?:using|use).*1 GPU', log)
        else:
            assert re.search(r'(?i)(?:using|use).*2 OpenMP', log)
    frame = lammps.Analyze(log_file=str(work/'console.log')).dfs[-1]
    _, _, _, _, forces = solver.read_traj_simple(work/'final.dump')
    return frame, forces, command


@pytest.mark.gpu
@pytest.mark.parametrize('backend', ['gpu', 'kokkos-cuda'])
@pytest.mark.parametrize('steps', [0, 100], ids=['single-point', 'nve'])
def test_lammps_accelerator(tmp_path, lammps_exec, gpu_required, backend, steps, record_property):
    probe = lammps.LAMMPS(work_dir=str(tmp_path), solver_path=lammps_exec)
    feature = 'gpu' if backend == 'gpu' else 'kokkos_cuda'
    gpu_required(probe.package[feature], f'{feature} missing from LAMMPS build')
    cpu, reference, _ = run_lj(tmp_path/'cpu', lammps_exec, 'cpu', steps)
    frame, forces, command = run_lj(tmp_path/backend, lammps_exec, backend, steps)
    record_property('command', command)
    assert len(frame) == steps+1 and np.isfinite(frame.to_numpy()).all()
    assert (frame['Atoms'] == 2).all() and forces.shape == (2, 3)
    record_property('force_difference_reduced_units', error_stats(reference, forces, 3e-5))
    record_property('potential_energy_difference_reduced_units', float(abs(frame.PotEng-cpu.PotEng).max()))
    np.testing.assert_allclose(forces, reference, atol=3e-5, rtol=0)
    np.testing.assert_allclose(frame.PotEng, cpu.PotEng, atol=1e-5, rtol=0)
    if not steps:
        r = 1.2
        force = 24*(r**-7 - 2*r**-13)
        np.testing.assert_allclose(reference, [[force, 0, 0], [-force, 0, 0]], atol=1e-10)
        assert cpu.PotEng.iat[0] == pytest.approx(4*(r**-12-r**-6), abs=1e-7)
    else:
        assert np.max(np.abs(frame.TotEng-frame.TotEng.iat[0])) < 3e-5


def test_kokkos_openmp_cpu(tmp_path, lammps_exec, record_property):
    import os
    executable = os.environ.get('LAMMPS_KOKKOS_OMP_EXEC', lammps_exec)
    assert shutil.which(executable), f'Cannot execute {executable}'
    probe = lammps.LAMMPS(work_dir=str(tmp_path), solver_path=executable)
    if not probe.package['kokkos_omp']:
        pytest.skip('LAMMPS KOKKOS build has no OpenMP backend')
    cpu, reference, _ = run_lj(tmp_path/'cpu', executable, 'cpu', 0)
    frame, forces, command = run_lj(tmp_path/'omp', executable, 'kokkos-omp', 0)
    record_property('command', command)
    np.testing.assert_allclose(frame.PotEng, cpu.PotEng, atol=1e-9, rtol=0)
    np.testing.assert_allclose(forces, reference, atol=1e-9, rtol=0)


def gromacs_run(molecule, executable, work, gpu, steps):
    work.mkdir()
    state = utils.deepcopy_mol(molecule)
    opts = md.MD(mol=state, interaction_profile='portable', thermo_freq=5, dump_freq=5)
    if steps:
        opts.add_md('nve', steps, time_step=.1)
    solver = gromacs.Gromacs(work_dir=str(work), solver_path=executable)
    solver.make_dat(state, file_name=opts.dat_file, velocity=bool(steps))
    solver.make_input(opts)
    solver.exec(omp=1, mpi=0, gpu=gpu)
    frame = MD_analyzer('gromacs', log_file=str(work/opts.log_file)).dfs[-1]
    log = '\n'.join(p.read_text(errors='replace') for p in work.rglob('run.log'))
    xyz, _, _, _, force = solver.read_traj_simple(str(work/opts.outstr))
    return frame, xyz, force, log


@pytest.mark.gpu
@pytest.mark.parametrize('steps', [0, 20], ids=['single-point', 'nve'])
def test_gromacs_cuda(molecule, gromacs_exec, tmp_path, gpu_required, steps, seeded_random, record_property):
    version = subprocess.run([gromacs_exec, '--version'], capture_output=True, text=True, timeout=20)
    assert version.returncode == 0, version.stderr
    gpu_required(re.search(r'GPU support:\s+CUDA', version.stdout), 'GROMACS is not a CUDA build')
    calc.set_velocity(molecule, 300)
    cpu, _, reference, _ = gromacs_run(molecule, gromacs_exec, tmp_path/'cpu', 0, steps)
    frame, xyz, force, log = gromacs_run(molecule, gromacs_exec, tmp_path/'cuda', 1, steps)
    assert '1 gpu selected for this run' in log.lower() and '-nb gpu' in log
    assert xyz.shape == (molecule.GetNumAtoms(), 3) and np.isfinite(xyz).all()
    assert np.isfinite(frame.to_numpy()).all()
    if steps:
        assert frame['Time'].iat[-1] == pytest.approx(steps*.1)
    else:
        # GPU PME order differs from the portable CPU setup. Use the existing
        # energy bound and 0.5 kJ/(mol nm) absolute force bound for this fixture.
        delta = abs(frame.PotEng.iat[-1]-cpu.PotEng.iat[-1])
        record_property('energy_error_kcal_mol', delta)
        assert delta <= .05
        limit = .5 / 41.84
        record_property('force_error_kcal_mol_angstrom', error_stats(reference, force, limit))
        np.testing.assert_allclose(force, reference, atol=limit, rtol=0)


def test_gromacs_mixed_double(molecule, gromacs_exec, tmp_path, record_property):
    import os
    executable = shutil.which(os.environ.get('GROMACS_DOUBLE_EXEC', 'gmx_d'))
    if not executable:
        pytest.skip('optional GROMACS double executable unavailable')
    version = subprocess.run([executable, '--version'], capture_output=True, text=True, timeout=20, check=True)
    assert re.search(r'Precision:\s+double', version.stdout)
    mixed, _, forces_mixed, _ = gromacs_run(molecule, gromacs_exec, tmp_path/'mixed', 0, 0)
    double, _, forces_double, _ = gromacs_run(molecule, executable, tmp_path/'double', 0, 0)
    assert np.isfinite(forces_double).all()
    record_property('force_error_kcal_mol_angstrom', error_stats(forces_double, forces_mixed, .5/41.84))
    record_property('energy_error_kcal_mol', float(abs(mixed.PotEng.iat[-1]-double.PotEng.iat[-1])))


@pytest.mark.gpu
@pytest.mark.parametrize('backend,feature', [('gpu', 'gpu'), ('kokkos-cuda', 'kokkos_cuda')])
def test_lammps_accelerated_gaff2(molecule, lammps_exec, tmp_path, gpu_required, backend, feature, record_property):
    from tests.helpers.lammps import comparison_options

    probe = lammps.LAMMPS(work_dir=str(tmp_path), solver_path=lammps_exec)
    gpu_required(probe.package[feature], f'{feature} missing from LAMMPS build')
    results = []
    for mode in ('cpu', backend):
        work = tmp_path/mode
        work.mkdir()
        options = comparison_options(molecule)
        solver = lammps.LAMMPS(work_dir=str(work), solver_path=lammps_exec)
        solver.make_dat(molecule, file_name=options.dat_file)
        solver.make_input(options)
        if mode == 'gpu':
            # Keep force calculation on the GPU. The sparse periodic fixture
            # can exceed the device neighbor bin limit during PPPM setup.
            script = work/options.input_file
            script.write_text('package gpu 1 neigh no\n' + script.read_text())
        flags = dict(gpu=int(mode != 'cpu'), kokkos='on' if mode == 'kokkos-cuda' else 'off')
        command = solver.exec(return_cmd=True, **flags)
        completed = solver.exec(**flags)
        log = (work/options.log_file).read_text(errors='replace')
        startup = (work/solver.output_file).read_text(errors='replace')
        assert completed.returncode == 0, log + startup + completed.stderr
        if mode == 'gpu':
            assert '-sf gpu' in command and re.search(r'\blj/cut/coul/long/gpu\b', log)
        elif mode == 'kokkos-cuda':
            assert '-sf kk' in command and re.search(r'(?i)(?:using|use).*1 GPU', startup)
            assert 'cuFFT' in log
        frame = lammps.Analyze(log_file=str(work/options.log_file)).dfs[-1]
        force = solver.read_traj_simple(work/options.outstr)[-1]
        assert force.shape == (molecule.GetNumAtoms(), 3)
        results.append((frame['PotEng'].iat[-1], force))
    (cpu, reference), (energy, force) = results
    # Bound the mixed-precision comparison in real units. These are portable
    # PPPM single points with the same coordinates and force field.
    limit = .5 / 41.84
    record_property('energy_error_kcal_mol', float(abs(energy-cpu)))
    record_property('force_error_kcal_mol_angstrom', error_stats(reference, force, limit))
    assert energy == pytest.approx(cpu, abs=.005)
    np.testing.assert_allclose(force, reference, atol=limit, rtol=0)

