import json
from pathlib import Path

import numpy as np
import pytest
from radonpy.core import poly, utils
from radonpy.sim import gromacs as backend, lammps
from radonpy.sim.preset import tg
from tests.test_equilibration import _shorten

FIXTURES = Path(__file__).parent/'fixtures'


@pytest.fixture
def liquid():
    np.random.seed(5)
    octane = utils.JSONToMol(str(FIXTURES/'pe_gaff2.json'))
    return poly.amorphous_cell(octane, 30, density=0.25)


def gromacs_tgmd(mol, work, **kwargs):
    return tg.TGMD(mol, work_dir=str(work), solver='gromacs', interaction_profile='portable', **kwargs)


def mdp(md, wf, mol):
    return dict(line.split(' = ') for line in backend.Gromacs._mdp(md, wf, mol, 0.0).splitlines())


def test_tg_workflows_are_accepted_by_gromacs(liquid, tmp_path):
    p = gromacs_tgmd(liquid, tmp_path)
    assert p.analyzer() is tg.TGMD_analyze_gromacs
    solver = backend.Gromacs(tmp_path)
    solver.make_dat(liquid)
    kwargs = {'barostat': 'C-rescale'}
    search = p.density_checker(t_start=300, t_stop=800, step=(800-300)*2e2, **kwargs)
    equilibration = p.equilibration(temp=800, step=5e5, **kwargs)
    for md in (search, equilibration, p.step_wise(800, 700, cooling_rate=8e3, **kwargs),
               p.quench(800, 700, cooling_rate=8e3, **kwargs), p.continuous(800, 700, cooling_rate=8e3, **kwargs)):
        solver.make_input(md, file_name='check.json')
    # Step counts given as floats (5e5) are integers, as in LAMMPS' run %i.
    assert mdp(equilibration, equilibration.wf[0], liquid)['nsteps'] == '500000'
    assert mdp(search, search.wf[0], liquid)['annealing-temp'] == '300 800'


def test_legacy_lammps_tg_is_unchanged(liquid, tmp_path):
    p = tg.TGMD(liquid, work_dir=str(tmp_path))
    assert p.solver == 'lammps' and p.interaction_profile is None and p.analyzer() is tg.TGMD_analyze
    solver = lammps.LAMMPS(work_dir=str(tmp_path), check_lammps_package=False)
    solver.make_input(p.step_wise(800, 700, cooling_rate=8e3), file_name='tg.in')
    text = (tmp_path/'tg.in').read_text()
    assert 'pair_style lj/charmm/coul/long 8.0 12.0' in text
    # Ten temperatures, each held and then ramped, and a final hold.
    assert text.count('\nrun 4000\n') == 21


@pytest.mark.parametrize('shift', [0.0, 0.02])
def test_step_wise_analysis_of_gromacs_stages(tmp_path, shift):
    # Density falls linearly with two slopes that meet at 400 K; the melt at
    # the highest temperature is below the 0.45 g/cm3 the analysis starts from,
    # or, shifted, stays above it.
    def density(t):
        return 1.04+shift-(2e-4 if t < 400 else 1.5e-3)*(t-400)
    frames, step = [], 0
    for t in np.arange(800, 50, -10):
        for temps in ([t]*5, np.linspace(t, t-10, 5)):
            frames.append({'Step': list(range(step, step+500, 100)), 'Temp': list(map(float, temps)),
                           'Density': [density(x) for x in temps]})
            step += 500
    frames.append({'Step': list(range(step, step+500, 100)), 'Temp': [50.0]*5, 'Density': [density(50)]*5})
    log = tmp_path/'tg.log'
    Path(str(log)+'.gmx.json').write_text(json.dumps({'frames': frames}))
    result = tg.TGMD_analyze_gromacs(log_file=str(log), save_dir=str(tmp_path)).step_wise()
    assert result['tg'] == pytest.approx(400, abs=1)
    assert result['tg_thermal_expansion_coef(upper_tg)'] == pytest.approx(-1.5e-3, rel=1e-6)
    assert result['tg_thermal_expansion_coef(below_tg)'] == pytest.approx(-2e-4, rel=1e-6)


@pytest.mark.engines
def test_tgmd_runs_with_gromacs(liquid, gromacs_exec, tmp_path, monkeypatch):
    np.random.seed(11)
    p = gromacs_tgmd(liquid, tmp_path, solver_path=gromacs_exec)
    for name in ('density_checker', 'equilibration', 'step_wise'):
        setattr(p, name, _shorten(getattr(p, name), 200))
    # Repeat the density search once: each GROMACS run keeps its own files.
    # The runs are too short for the density fit, so only their logs are read.
    searches = []

    def search(self, index):
        frame = self.read_log(self.log_file)[-1]
        searches.append(self.log_file)
        return {'tg_init_density': frame['Density'].iloc[-1], 'tg_init_density_check': index > 0, 'tg_next_temp': 850}
    stages = []

    def step_wise(self):
        stages.extend(self.read_log(self.log_file))
        return {'tg': 0.0}
    monkeypatch.setattr(tg.TGMD_analysis, 'density_checker', search)
    monkeypatch.setattr(tg.TGMD_analysis, 'step_wise', step_wise)
    mol, data = p.exec(temp=300, min_temp=810, interval_temp=10, cooling_rate=400, barostat='C-rescale',
                       omp=2, mpi=0)
    assert [Path(s).name for s in searches] == ['tg_pre_01.log', 'tg_pre_02.log']
    assert not list(Path(p.work_dir_tg).rglob('*.next'))
    assert data['tg_max_temp'] == 850
    # 850, 840, 830 and 820 K held and ramped, then held at 810 K.
    assert len(stages) == 9
    held = [frame['Temp'].mean() for frame in stages[0::2]]
    np.testing.assert_allclose(held, [850, 840, 830, 820, 810], atol=60)
    assert mol.GetNumAtoms() == liquid.GetNumAtoms()

@pytest.mark.parametrize('fault', ['none', 'returncode', 'data', 'dump'])
def test_tg_density_search_transactions(molecule, tmp_path, monkeypatch, fault):
    import re
    import subprocess
    from radonpy.core.utils import RadonPyError
    from tests.test_lammps_io import dump_text

    preset = tg.TGMD(molecule, work_dir=str(tmp_path), prefix='sample', pre_dat_file='custom.data')
    work = Path(preset.work_dir_tg)
    solver = lammps.LAMMPS(work_dir=str(work), check_lammps_package=False)
    monkeypatch.setattr(preset, 'get_solver', lambda: solver)
    stages = []
    inputs = []

    def execute(input_file, **kwargs):
        script = (work/input_file).read_text()
        source = re.search(r'^read_data\s+(\S+)', script, re.MULTILINE)[1]
        dest = re.findall(r'^write_data\s+(\S+)', script, re.MULTILINE)[-1]
        dump = re.findall(r'^write_dump\s+all\s+custom\s+(\S+)', script, re.MULTILINE)[-1]
        log = re.search(r'^log\s+(\S+)', script, re.MULTILINE)[1]
        (work/log).write_text('Per MPI rank memory allocation\nStep Density\n0 0.5\nLoop time of 1\n')
        stages.append(input_file)
        inputs.append((work/source).read_bytes())
        search = input_file == preset.pre_in_file
        if search:
            assert source == 'custom.data' and dest == 'custom.data.next'
        if len(stages) == 2 and fault == 'returncode':
            return subprocess.CompletedProcess([], 2)
        if len(stages) != 2 or fault != 'data':
            (work/dest).write_bytes(f'stage {len(stages)}'.encode())
        if len(stages) != 2 or fault != 'dump':
            (work/dump).write_text(dump_text(molecule.GetNumAtoms()))
        return subprocess.CompletedProcess([], 0)

    def density(self, index):
        return {'tg_init_density': .5, 'tg_init_density_check': index == 1, 'tg_next_temp': 850}

    monkeypatch.setattr(solver, 'exec', execute)
    monkeypatch.setattr(tg.TGMD_analysis, 'density_checker', density)
    monkeypatch.setattr(tg.TGMD_analysis, 'step_wise', lambda self: {'tg': 500})
    if fault == 'none':
        final, _ = preset.exec(temp=300, min_temp=830, cooling_rate=20, omp=0, mpi=0)
        assert final.GetNumAtoms() == molecule.GetNumAtoms()
        assert stages == [preset.pre_in_file, preset.pre_in_file, preset.eq_in_file, preset.in_file]
        assert (work/'custom.data').read_bytes() == b'stage 2'
        assert not (work/'custom.data.next').exists()
    else:
        match = {'returncode': 'return code 2', 'data': 'data file is missing', 'dump': 'trajectory is missing'}[fault]
        with pytest.raises(RadonPyError, match=match):
            preset.exec(temp=300, min_temp=830, cooling_rate=20, omp=0, mpi=0)
        assert stages == [preset.pre_in_file, preset.pre_in_file]
        assert (work/'custom.data').read_bytes() == b'stage 1'
    assert inputs[0] != inputs[1] == b'stage 1'


@pytest.mark.engines
def test_tgmd_runs_with_lammps(liquid, lammps_exec, tmp_path, monkeypatch):
    p = tg.TGMD(liquid, work_dir=str(tmp_path), solver_path=lammps_exec)
    for name in ('density_checker', 'equilibration', 'step_wise'):
        setattr(p, name, _shorten(getattr(p, name), 200))
    searches = []

    def search(self, index):
        frame = self.dfs[-1]
        assert np.isfinite(frame['Density']).all()
        searches.append(index)
        return {'tg_init_density': frame['Density'].iat[-1], 'tg_init_density_check': index > 0,
                'tg_next_temp': 850}

    def fit(self):
        assert len(self.dfs) >= 5
        assert all(np.isfinite(frame['Temp']).all() for frame in self.dfs)
        return {'tg': 0.0}

    monkeypatch.setattr(tg.TGMD_analysis, 'density_checker', search)
    monkeypatch.setattr(tg.TGMD_analysis, 'step_wise', fit)
    mol, data = p.exec(temp=300, min_temp=830, interval_temp=10, cooling_rate=400,
                       omp=0, mpi=0, opt='off', intel='off')
    assert searches == [0, 1] and data['tg_max_temp'] == 850
    assert mol.GetNumAtoms() == liquid.GetNumAtoms()
    assert np.isfinite(mol.GetConformer().GetPositions()).all()
    work = Path(p.work_dir_tg)
    for path in (p.pre_dat_file, p.pre_log_file, p.eq_log_file, p.log_file, p.step_wise(850, 830).outstr):
        assert (work/path).stat().st_size > 0
    assert not (work/(p.pre_dat_file+'.next')).exists()

