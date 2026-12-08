from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from radonpy.core import poly, utils
from radonpy.sim.preset import sp

FIXTURES = Path(__file__).parent/'fixtures'


@pytest.fixture
def cell():
    np.random.seed(7)
    ester = utils.JSONToMol(str(FIXTURES/'pmma_gaff2.json'))
    return poly.amorphous_cell(ester, 6, density=0.2)


def frames(cell, n=3):
    """Perturbed structures in slightly different boxes, on the XTC grid (0.01 angstrom) so both engines read them exactly."""
    rng = np.random.default_rng(1)
    xyz = cell.GetConformer().GetPositions()
    lengths = np.array([cell.cell.dx, cell.cell.dy, cell.cell.dz])
    return (np.round([xyz+rng.normal(scale=0.05, size=xyz.shape) for _ in range(n)], 2),
            np.round([lengths*(1+0.01*k) for k in range(n)], 2))


def write_eq_trajectory(work, xyz, lengths):
    """The eq3 trajectory as LAMMPS (dump, wrapped with image flags) and GROMACS (xtc) write it."""
    from mdtraj.formats import XTCTrajectoryFile
    work.mkdir()
    with open(work/'eq3.dump', 'w') as dump:
        for k, (x, box) in enumerate(zip(xyz, lengths)):
            image = np.floor(x/box).astype(int)
            dump.write('ITEM: TIMESTEP\n%d\nITEM: NUMBER OF ATOMS\n%d\nITEM: BOX BOUNDS pp pp pp\n' % (k*1000, len(x)))
            dump.write(''.join('0 %.10f\n' % b for b in box))
            dump.write('ITEM: ATOMS id x y z ix iy iz vx vy vz\n')
            dump.write(''.join('%d %.10f %.10f %.10f %d %d %d 0 0 0\n' % (i+1, *p, *m)
                               for i, (p, m) in enumerate(zip(x-image*box, image))))
    boxes = np.zeros((len(xyz), 3, 3))
    boxes[:, [0, 1, 2], [0, 1, 2]] = lengths/10
    with XTCTrajectoryFile(str(work/'eq3.xtc'), 'w') as xtc:
        xtc.write(xyz/10, time=np.arange(len(xyz), dtype=float), step=np.arange(len(xyz))*1000, box=boxes)


def rerun(cell, engine, executable, work, xyz, lengths):
    write_eq_trajectory(work, xyz, lengths)
    p = sp.Rerun(cell, work_dir=str(work), solver_path=executable, idx=3, solver=engine, interaction_profile='portable')
    p.exec(omp=1, mpi=0, gpu=0,
        analysis_kwargs={
            'init': 0,
            'width': 2
        }
    )
    return p.analyze().dfs[-1].reset_index(drop=True)


@pytest.mark.engines
def test_energy_decomposition_matches_lammps(cell, engines, tmp_path):
    xyz, lengths = frames(cell)
    lmp, gmx = (rerun(cell, engine, engines[engine], tmp_path/engine, xyz, lengths) for engine in ('lammps', 'gromacs'))
    assert len(lmp) == len(gmx) == len(xyz)
    np.testing.assert_allclose(gmx['Volume'], np.prod(lengths, axis=1), rtol=1e-6)
    # Real and reciprocal space are split differently by PPPM and PME, so electrostatics are compared as sums.
    np.testing.assert_allclose(gmx['E_vdwl'], lmp['E_vdwl'], rtol=1e-5)
    np.testing.assert_allclose(gmx['E_coul']+gmx['E_long'], lmp['E_coul']+lmp['E_long'], rtol=1e-5, atol=1e-3)
    sums = {}
    for i in range(6):
        vdw, coul, long = ('v_mol%i_%s_intra' % (i, k) for k in ('evdw', 'ecoul', 'elong'))
        np.testing.assert_allclose(gmx[vdw], lmp[vdw], rtol=1e-5, atol=5e-4)
        sums[i] = gmx[coul]+gmx[long]
        # LAMMPS group/group kspace is accurate to about 1e-4 of its +-60 kcal/mol parts.
        np.testing.assert_allclose(sums[i], lmp[coul]+lmp[long], atol=0.05)
    # The GROMACS intramolecular electrostatics are those of the molecule alone, which plain LAMMPS PPPM gives exactly.
    alone = utils.deepcopy_mol(cell)
    atoms = Chem.GetMolFrags(alone)[0]
    for atom in alone.GetAtoms():
        if atom.GetIdx() not in atoms:
            atom.SetDoubleProp('AtomicCharge', 0.0)
            atom.SetDoubleProp('ff_epsilon', 0.0)
    exact = rerun(alone, 'lammps', engines['lammps'], tmp_path/'alone', xyz, lengths)
    np.testing.assert_allclose(-sums[0], exact['E_coul']+exact['E_long'], rtol=1e-5, atol=1e-3)

def logged_sp(frame, n, ids, selection):
    from tests.test_sp_analysis import sp_oracle
    ced = []
    for key, energy in zip(('evdw', 'ecoul', 'elong'), ('E_vdwl', 'E_coul', 'E_long')):
        cols = [f'v_mol{i}_{key}_intra' for i in ids]
        ced.append(-frame[cols].mean(axis=1).to_numpy() - frame[energy].to_numpy()/n)
    volume = frame['Volume'].to_numpy() if 'Volume' in frame else frame[['Lx','Ly','Lz']].prod(axis=1).to_numpy()
    with np.errstate(invalid='ignore'):
        return sp_oracle((np.column_stack(ced)*4184/(volume[:, None]*1e-24*6.02214076e23/n))[selection])


def rerun_tail(preset):
    import re
    from radonpy.sim import lammps, md

    if preset.solver == 'lammps':
        opts = preset.rerun()
        workflow = opts.wf[-1]
        def remap(line):
            return re.sub(r'mol(\d+)', lambda m: f'mol{31+int(m[1])}', line)
        commands = [remap(s) for s in workflow.add if re.search(r'\bmol[0-8](?:_|\b)', s)]
        workflow.add = [re.sub(r'(group mol\d+ molecule )(\d+)', lambda m: m[1]+str(int(m[2])+31), s)
                        for s in commands]
        workflow.thermo_style = [remap(c) for c in workflow.thermo_style
                                 if not c.startswith('v_mol') or re.match(r'v_mol[0-8]_', c)]
        assert sum(s.startswith('group mol') for s in workflow.add) == 9
        opts.log_file = 'tail.log'
        solver = lammps.LAMMPS(work_dir=preset.work_dir, solver_path=preset.solver_path, check_lammps_package=False)
        solver.make_input(opts, file_name='tail.in')
        cp = solver.exec(input_file='tail.in', output_file='tail.stdout', omp=0, opt='on')
        assert cp.returncode == 0, cp.stderr + cp.stdout
        return lammps.Analyze(log_file=str(Path(preset.work_dir)/opts.log_file),
                              ignore_log=sp.IGNORE_LOG).dfs[-1]
    from mdtraj.formats import XTCTrajectoryFile
    with XTCTrajectoryFile(str(Path(preset.work_dir)/'eq3.xtc')) as trajectory:
        xyz, _, _, box = trajectory.read()
    lengths = box[:, [0, 1, 2], [0, 1, 2]] * 10
    solver = preset.get_solver()
    opts = md.MD(mol=preset.mol, interaction_profile='portable')
    columns = {}
    for i, indices in enumerate(Chem.GetMolFrags(preset.mol)[31:], 31):
        alone = utils.deepcopy_mol(preset.mol)
        for atom in alone.GetAtoms():
            if atom.GetIdx() not in indices:
                atom.SetDoubleProp('AtomicCharge', 0.)
                atom.SetDoubleProp('ff_epsilon', 0.)
        frame = solver.rerun(opts, alone, xyz*10, lengths, name=f'tail_{i}', omp=1)
        for c, energy in zip(('evdw', 'ecoul', 'elong'), ('E_vdwl', 'E_coul', 'E_long')):
            columns[f'v_mol{i}_{c}_intra'] = -frame[energy].to_numpy()
    return columns


@pytest.mark.engines
@pytest.mark.parametrize('engine', ['lammps', 'gromacs'])
@pytest.mark.parametrize('n', [6, 31, 32, pytest.param(40, marks=pytest.mark.slow)])
def test_real_rerun_sampling(n, engine, request, tmp_path, seeded_random, record_property):
    import re
    from matplotlib import pyplot as plt

    executable = request.getfixturevalue(engine+'_exec')
    ester = utils.JSONToMol(str(FIXTURES/'pmma_gaff2.json'))
    system = poly.amorphous_cell(ester, n, density=.2)
    xyz, lengths = frames(system)
    write_eq_trajectory(tmp_path/'calc', xyz, lengths)
    job = sp.Rerun(system, work_dir=str(tmp_path/'calc'), solver_path=executable,
                   idx=3, solver=engine, interaction_profile='portable')
    kwargs = dict(init=0, last=2, width=2, f_width=2)
    try:
        if engine == 'gromacs' and n == 6:
            _, actual = job.exec_gromacs(omp=1, analysis_kwargs=kwargs)
        else:
            _, actual = job.exec(omp=int(engine == 'gromacs'), mpi=0, analysis_kwargs=kwargs)
    finally:
        plt.close('all')
    frame = job.analyze().dfs[-1].copy()
    assert len(frame) == 3
    ids = range(min(n, 31))
    for component in ('evdw', 'ecoul', 'elong'):
        assert {int(m[1]) for col in frame if (m := re.fullmatch(rf'v_mol(\d+)_{component}_intra', col))} == set(ids)
    assert np.isfinite(frame.filter(regex=r'^v_mol|^E_vdwl$|^E_coul$|^E_long$').to_numpy()).all()
    if 'Volume' not in frame:
        frame['Volume'] = frame[['Lx','Ly','Lz']].prod(axis=1)
    np.testing.assert_allclose(frame['Volume'], np.prod(lengths, axis=1), rtol=1e-6)
    expected = logged_sp(frame, n, ids, slice(0, 2))
    for key, value in expected.items():
        np.testing.assert_allclose(actual[key], value, rtol=1e-6, atol=1e-9, equal_nan=True)
    assert np.isfinite(actual['sp_ced'])
    record_property('sampled_sp', repr(expected))
    if n == 6:
        with pytest.raises(ValueError, match='interval is empty'):
            job.analyze().Solubility_Parameter()
    if n == 40:
        tail = rerun_tail(job)
        if engine == 'lammps':
            for key in ('E_vdwl', 'E_coul', 'E_long'):
                np.testing.assert_allclose(frame[key], tail[key], atol=1e-8, rtol=0)
        assert len([c for c in tail if re.fullmatch(r'v_mol\d+_evdw_intra', c)]) == 9
        for i in range(31, 40):
            for component in ('evdw', 'ecoul', 'elong'):
                key = f'v_mol{i}_{component}_intra'
                frame[key] = np.asarray(tail[key])
        full = logged_sp(frame, n, range(40), slice(0, 2))
        record_property('full_40_sp', repr(full))
        record_property('sample_minus_full', repr({k: expected[k]-v for k, v in full.items()}))
        record_property('relative_difference', repr({k: (expected[k]-v)/abs(v) for k,v in full.items() if v}))


@pytest.mark.parametrize('engine', ['lammps', 'gromacs'])
@pytest.mark.parametrize('style', ['omitted', 'none', 'empty'])
def test_rerun_default_analysis_arguments(molecule, tmp_path, monkeypatch, engine, style):
    import pandas as pd
    from types import SimpleNamespace
    from tests.test_sp_analysis import synthetic_sp

    xyz, lengths = frames(molecule)
    write_eq_trajectory(tmp_path/'calc', xyz, lengths)
    job = sp.Rerun(molecule, work_dir=str(tmp_path/'calc'), idx=3, solver=engine)
    frame, _ = synthetic_sp(n=1)
    original_analyze = sp.SPMD_analysis.__new__(sp.SPMD_analysis)
    original_analyze.dfs = [frame.iloc[:3]]
    original_analyze.n_molecules = 1
    original_analyze.save_dir = str(tmp_path)
    monkeypatch.setattr(job, 'analyze', lambda **kwargs: original_analyze)
    if engine == 'lammps':
        options = job.rerun()
        def md_arguments(**kwargs):
            assert 'analysis_kwargs' not in kwargs
            return options
        monkeypatch.setattr(job, 'rerun', md_arguments)
        dummy = SimpleNamespace(make_dat=lambda *args, **kwargs: None,
                                _use_kokkos=lambda gpu: False, run=lambda *args, **kwargs: molecule)
        monkeypatch.setattr(sp.lammps, 'LAMMPS', lambda **kwargs: dummy)
    else:
        dummy = SimpleNamespace(rerun=lambda *args, **kwargs: pd.DataFrame(
            {'E_vdwl': [-1.]*3, 'E_coul': [-1.]*3, 'E_long': [-1.]*3}))
        monkeypatch.setattr(job, 'get_solver', lambda: dummy)
    kwargs = {'omitted': {}, 'none': {'analysis_kwargs': None}, 'empty': {'analysis_kwargs': {}}}[style]
    with pytest.raises(ValueError, match='interval is empty'):
        job.exec(omp=0, mpi=0, **kwargs)

