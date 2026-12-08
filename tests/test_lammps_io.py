import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from radonpy.core import utils
from radonpy.sim import lammps, md
from radonpy.sim.preset.sp import SPMD


def dump_text(n, offset=1, reverse=True):
    rows = ['ITEM: TIMESTEP', '0', 'ITEM: NUMBER OF ATOMS', str(n),
            'ITEM: BOX BOUNDS pp pp pp', '-30 30', '-31 31', '-32 32',
            'ITEM: ATOMS id x y z xu yu zu vx vy vz fx fy fz']
    for i in (range(n, 0, -1) if reverse else range(1, n + 1)):
        rows.append(f'{i} {offset} 2 3 {offset} 2 3 {i/100} .02 .03 {i} 5 6')
    return '\n'.join(rows) + '\n'


@pytest.fixture
def setup_io(molecule, tmp_path):
    solver = lammps.LAMMPS(work_dir=str(tmp_path), check_lammps_package=False)
    options = md.MD(mol=molecule)
    return solver, options


def molecule_state(mol):
    return (mol.GetConformer().GetPositions().tolist(), mol.cell.to_dict(),
            [[a.GetPropsAsDict().get(k) for k in ('vx', 'vy', 'vz')] for a in mol.GetAtoms()])


@pytest.mark.parametrize('old,outputs,rc,error', [
    (False, 'both', 0, None), (True, 'none', 2, 'return code 2'),
    (True, 'none', 0, 'data file is missing'), (False, 'data', 0, 'trajectory is missing'),
    (False, 'dump', 0, 'data file is missing'), (True, 'both', 0, None),
    (True, 'both', 9, 'return code 9'),
], ids=['IO-01', 'IO-02', 'IO-03', 'IO-04', 'IO-05', 'IO-06', 'IO-08'])
def test_run_checks_current_outputs(setup_io, molecule, tmp_path, monkeypatch, old, outputs, rc, error):
    solver, options = setup_io
    data, dump = tmp_path/options.write_data, tmp_path/options.outstr
    n = molecule.GetNumAtoms()
    old_values = {data: b'previous data\x00', dump: dump_text(n, -11).encode()}
    if old:
        for path, payload in old_values.items():
            path.write_bytes(payload)
    state = molecule_state(molecule)

    def execute(**kwargs):
        if outputs in ('both', 'data'):
            data.write_bytes(b'current data')
        if outputs in ('both', 'dump'):
            dump.write_text(dump_text(n))
        return subprocess.CompletedProcess(['lmp'], rc, '', '')

    monkeypatch.setattr(solver, 'exec', execute)
    if error:
        with pytest.raises(utils.RadonPyError, match=error):
            solver.run(options, mol=molecule)
        assert molecule_state(molecule) == state
    else:
        result = solver.run(options, mol=molecule)
        np.testing.assert_allclose(result.GetConformer().GetPositions(), np.tile([1, 2, 3], (n, 1)))
        assert result.GetAtomWithIdx(n-1).GetDoubleProp('vx') == n/100
        assert result.cell.dx == 60
    for path, payload in old_values.items():
        backups = list(tmp_path.glob(path.name + '.bak.*'))
        assert len(backups) == int(old)
        if old:
            assert re.search(r'\.bak\.[0-9a-f]{32}$', backups[0].name)
            assert backups[0].read_bytes() == payload


def test_backup_generations(setup_io, molecule, tmp_path, monkeypatch):
    solver, options = setup_io
    data, dump = tmp_path/options.write_data, tmp_path/options.outstr
    n = molecule.GetNumAtoms()
    content = [(str(i).encode(), dump_text(n, i).encode()) for i in range(3)]
    data.write_bytes(content[0][0])
    dump.write_bytes(content[0][1])
    runs = iter(content[1:])

    def execute(**kwargs):
        a, b = next(runs)
        data.write_bytes(a)
        dump.write_bytes(b)
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(solver, 'exec', execute)
    for _ in range(2):
        solver.run(options)
    for i, path in enumerate((data, dump)):
        assert sorted(p.read_bytes() for p in tmp_path.glob(path.name+'.bak.*')) == sorted(x[i] for x in content[:2])
        assert path.read_bytes() == content[-1][i]


@pytest.mark.parametrize('target', ['same-output', 'input', 'dat_file', 'output', 'log_file',
                                    'rst1_file', 'rst2_file', 'dump_file', 'xtc_file', 'rerun'])
@pytest.mark.parametrize('alias', ['relative', 'absolute', 'symlink'])
def test_protected_output_paths(setup_io, molecule, tmp_path, monkeypatch, target, alias):
    solver, options = setup_io
    options.xtc_file = 'trajectory.xtc'
    if target == 'rerun':
        options = SPMD(molecule, work_dir=str(tmp_path), idx=3).rerun()
        protected = 'eq3.dump'
    else:
        protected = {'same-output': options.outstr, 'input': solver.input_file,
                     'output': solver.output_file}.get(target) or getattr(options, target)
    original = tmp_path/protected
    original.parent.mkdir(exist_ok=True, parents=True)
    original.write_bytes(b'protected')
    if alias == 'absolute':
        collision = str(original)
    elif alias == 'symlink':
        link = tmp_path/'alias'
        try:
            link.symlink_to(original)
        except (NotImplementedError, PermissionError) as exc:
            pytest.skip(f'symlink unavailable: {exc}')
        collision = link.name
    else:
        collision = './'+protected
    monkeypatch.setattr(solver, 'exec', lambda **kw: pytest.fail('process launched before path validation'))
    with pytest.raises(utils.RadonPyError, match='Conflicting.*paths'):
        solver.run(options, mol=molecule, last_data=collision)
    if target == 'rerun':
        with pytest.raises(utils.RadonPyError, match='Conflicting.*paths'):
            solver.run(options, mol=molecule, last_str=collision)
    assert original.read_bytes() == b'protected'
    assert not list(tmp_path.rglob('*.bak.*'))


@pytest.mark.parametrize('write_final', [False, True], ids=['omitted', 'distinct-paths'])
def test_rerun_can_omit_final_outputs(setup_io, molecule, tmp_path, monkeypatch, write_final):
    solver, _ = setup_io
    settings = {'last_data': 'final.data', 'last_str': 'final.dump'} if write_final else {}
    options = SPMD(molecule, work_dir=str(tmp_path), idx=3).rerun(**settings)
    trajectory = tmp_path/'eq3.dump'
    trajectory.write_text(dump_text(molecule.GetNumAtoms()))
    saved = trajectory.read_bytes()
    def execute(**kwargs):
        if write_final:
            (tmp_path/'final.data').write_bytes(b'new data')
            (tmp_path/'final.dump').write_text(dump_text(molecule.GetNumAtoms()))
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(solver, 'exec', execute)
    result = solver.run(options, mol=molecule)
    if write_final:
        expected = np.tile([1., 2., 3.], (molecule.GetNumAtoms(), 1))
        np.testing.assert_allclose(result.GetConformer().GetPositions(), expected)
    else:
        assert result is molecule
    assert 'rerun eq3.dump' in (tmp_path/solver.input_file).read_text()
    assert trajectory.read_bytes() == saved
    assert not list(tmp_path.rglob('*.bak.*'))
    assert (tmp_path/'final.data').exists() is write_final
    assert (tmp_path/'final.dump').exists() is write_final


@pytest.mark.parametrize('rc', [0, 3, None], ids=['success', 'failed', 'exception'])
def test_exec_log_and_parent_cwd(tmp_path, monkeypatch, rc):
    monkeypatch.chdir(tmp_path)
    Path('work/logs').mkdir(parents=True)
    solver = lammps.LAMMPS(work_dir='work', check_lammps_package=False)
    initial = Path.cwd()
    seen = []

    def process(command, **kwargs):
        if command[-1] == '--version':
            return subprocess.CompletedProcess(command, 0, 'Open MPI 5', '')
        seen.extend(command)
        assert kwargs['cwd'] == 'work'
        assert Path.cwd() == initial
        if rc is None:
            raise OSError('launch failed')
        return subprocess.CompletedProcess(command, rc, 'test stdout', 'test stderr')

    monkeypatch.setattr(lammps.subprocess, 'run', process)
    if rc is None:
        with pytest.raises(OSError, match='launch failed'):
            solver.exec(output_file='logs/actual.log')
    else:
        completed = solver.exec(output_file='logs/actual.log')
        assert completed.returncode == rc
        text = Path('work/logs/actual.log').read_text()
        assert seen[0] in text and '-log logs/actual.log' in seen[0]
        assert 'test stdout\ntest stderr' in text and f'LAMMPS returncode = {rc}' in text
    assert Path.cwd() == initial


@pytest.mark.parametrize('reverse', [False, True])
def test_dump_atom_order(setup_io, tmp_path, reverse):
    solver, _ = setup_io
    path = tmp_path/'frame.dump'
    path.write_text(dump_text(2, reverse=reverse))
    unwrapped, wrapped, box, velocity, force = solver.read_traj_simple(path)
    np.testing.assert_array_equal(unwrapped, [[1, 2, 3], [1, 2, 3]])
    np.testing.assert_array_equal(wrapped, unwrapped)
    np.testing.assert_array_equal(box, [[-30, 30], [-31, 31], [-32, 32]])
    np.testing.assert_array_equal(velocity, [[.01, .02, .03], [.02, .02, .03]])
    np.testing.assert_array_equal(force, [[1, 5, 6], [2, 5, 6]])


@pytest.mark.parametrize('kind,count', [('blank', 0), ('no-header', 0), ('double', 2)])
def test_dump_requires_exactly_one_frame(setup_io, tmp_path, kind, count):
    solver, _ = setup_io
    path = tmp_path/'frames.dump'
    path.write_text({'blank': '', 'no-header': 'not a dump\n', 'double': 2*dump_text(2)}[kind])
    with pytest.raises(utils.RadonPyError, match=f'exactly one frame, but found {count}'):
        solver.read_traj_simple(path)

