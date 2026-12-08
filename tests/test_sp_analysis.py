import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from radonpy.sim.preset.sp import SPMD_analysis


@pytest.mark.parametrize('n', [1, 6, 30, 31, 32, 100])
def test_sp_full_molecule_normalization(n, tmp_path):
    data = {'Time': [0, 1, 2, 3], 'Volume': [500*n]*4,
            'E_vdwl': [-12*n]*4, 'E_coul': [-5*n]*4, 'E_long': [-2.5*n]*4}
    for i in range(min(n, 31)):
        for key, value in [('evdw', 10), ('ecoul', 4), ('elong', 2)]:
            data[f'v_mol{i}_{key}_intra'] = [value]*4
    analysis = SPMD_analysis.__new__(SPMD_analysis)
    analysis.dfs = [pd.DataFrame(data)]
    analysis.save_dir = str(tmp_path)
    analysis.n_molecules = n
    try:
        result = analysis.Solubility_Parameter(init=0, width=2, f_width=2)
    finally:
        plt.close('all')
    factor = 4184 / (500e-24 * 6.02214076e23)
    assert result['sp_ced'] == pytest.approx(3.5*factor, rel=1e-6)
    for key, value in [('sp_total', 3.5), ('sp_vdw', 2), ('sp_ele', 1.5), ('sp_ele_short', 1), ('sp_ele_long', .5)]:
        assert result[key] == pytest.approx(np.sqrt(value*factor), rel=1e-6)

COMPONENTS = ('evdw', 'ecoul', 'elong')
TOTALS = ('E_vdwl', 'E_coul', 'E_long')


def synthetic_sp(n=32, samples=None):
    count = min(n, 31) if samples is None else samples
    volume = n*np.array([400., 800., 500., 600.])
    cohesion = np.array([[1., 2., 3.], [5., 2., 1.], [7., 3., 2.], [2., 1., 2.]])
    logs = 1 + np.arange(count)[None, :, None]/100 + np.arange(4)[:, None, None]/10 + np.arange(3)
    total = n*(-logs.mean(axis=1) - cohesion)
    frame = pd.DataFrame(dict(Step=np.arange(4)*100, Time=np.arange(4)*100, Volume=volume))
    for k, (name, total_name) in enumerate(zip(COMPONENTS, TOTALS)):
        frame[total_name] = total[:, k]
        for i in range(count):
            frame[f'v_mol{i}_{name}_intra'] = logs[:, i, k]
    return frame, cohesion*4184/(volume[:, None]/n*1e-24*6.02214076e23)


def sp_oracle(ced):
    vdw, short, long = ced.T
    return dict(sp_ced=ced.sum(axis=1).mean(), sp_total=np.sqrt(ced.sum(axis=1)).mean(),
                sp_vdw=np.sqrt(vdw).mean(), sp_ele=np.sqrt(short+long).mean(),
                sp_ele_short=np.sqrt(short).mean(), sp_ele_long=np.sqrt(long).mean())


def analyze_sp(frame, path, n, **kwargs):
    analyze = SPMD_analysis.__new__(SPMD_analysis)
    analyze.dfs = [frame]
    analyze.save_dir = str(path)
    analyze.n_molecules = n
    options = dict(init=0, width=2, f_width=2)
    options.update(kwargs)
    try:
        return analyze.Solubility_Parameter(**options)
    finally:
        plt.close('all')


@pytest.mark.parametrize('init,last', [(0, None), (1, 3), (-3, -1)])
@pytest.mark.parametrize('dimensions', [False, True], ids=['volume', 'axes'])
def test_sp_sampled_molecules_and_time_average(tmp_path, init, last, dimensions):
    frame, expected = synthetic_sp()
    if dimensions:
        frame['Lx'], frame['Ly'], frame['Lz'] = 10, 20, frame.pop('Volume') / 200
    result = analyze_sp(frame, tmp_path, 32, init=init, last=last)
    assert result == pytest.approx(sp_oracle(expected[init:last]), rel=1e-6)


@pytest.mark.parametrize('init,last', [(1, 1), (3, 1), (10, None), (-1, -3)])
def test_sp_invalid_intervals(tmp_path, init, last):
    with pytest.raises(ValueError, match='interval is empty'):
        analyze_sp(synthetic_sp()[0], tmp_path, 32, init=init, last=last)


@pytest.mark.parametrize('samples', [30, 32, 31])
def test_sp_invalid_sample_counts(tmp_path, samples):
    frame, _ = synthetic_sp(100, samples)
    if samples == 31:
        frame = frame.drop(columns='v_mol30_elong_intra')
    with pytest.raises(ValueError, match='sampling count|Number of columns'):
        analyze_sp(frame, tmp_path, 100)


@pytest.mark.parametrize('n', [0, -1, None])
def test_sp_missing_or_nonpositive_count(tmp_path, n):
    with pytest.raises(ValueError, match='n_molecules'):
        analyze_sp(synthetic_sp()[0], tmp_path, n)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_sp_nonfinite_intra(tmp_path, value):
    frame, _ = synthetic_sp()
    frame.loc[1, 'v_mol0_ecoul_intra'] = value
    with pytest.raises(ValueError, match='Non-finite intramolecular'):
        analyze_sp(frame, tmp_path, 32, init=1, last=3)


def test_sp_nonfinite_outside_window(tmp_path):
    frame, expected = synthetic_sp()
    frame.loc[0, 'v_mol0_ecoul_intra'] = np.nan
    assert analyze_sp(frame, tmp_path, 32, init=1) == pytest.approx(sp_oracle(expected[1:]), rel=1e-6)


@pytest.mark.parametrize('engine', ['lammps', 'gromacs'])
def test_sp_preset_count_and_native_log(tmp_path, engine):
    import json
    from rdkit import Chem
    from radonpy.sim.preset.sp import SPMD

    frame, expected = synthetic_sp()
    preset = SPMD(Chem.MolFromSmiles('.'.join(['C']*32)), work_dir=str(tmp_path), idx=3, solver=engine)
    path = tmp_path/preset.log_file
    if engine == 'gromacs':
        path.with_suffix(path.suffix + '.gmx.json').write_text(json.dumps({'frames': [frame.to_dict('list')]}))
    else:
        body = ['Per MPI rank memory allocation', ' '.join(frame.columns)]
        body += [' '.join(map(str, row)) for row in frame.to_numpy()]
        path.write_text('\n'.join([*body, 'Loop time of 1']) + '\n')
    analyze = preset.analyze(save_dir=str(tmp_path))
    assert analyze.n_molecules == 32
    try:
        assert analyze.Solubility_Parameter(init=0, width=2, f_width=2) == pytest.approx(sp_oracle(expected), rel=1e-6)
    finally:
        plt.close('all')


class AcceptedInvalidSPInput(AssertionError):
    """The specified invalid input reached a return instead of validation."""


@pytest.mark.parametrize('issue', [
    pytest.param(issue, marks=pytest.mark.xfail(
        strict=True, raises=AcceptedInvalidSPInput, reason='R05-B: missing input validation'))
    for issue in ('ids', 'energy-nan', 'energy-inf', 'volume-zero', 'volume-negative',
                  'volume-nan', 'volume-inf')
])
def test_sp_rejects_invalid_physical_input(tmp_path, issue):
    frame, _ = synthetic_sp()
    n = 32
    if issue == 'ids':
        frame = frame.rename(columns={'v_mol0_ecoul_intra': 'v_mol99_ecoul_intra'})
    else:
        column = 'E_vdwl' if issue.startswith('energy') else 'Volume'
        frame.loc[1, column] = {'nan': np.nan, 'inf': np.inf, 'zero': 0, 'negative': -1}[issue.split('-')[1]]
    try:
        analyze_sp(frame, tmp_path, n)
    except ValueError as exc:
        assert str(exc) and 'interval is empty' not in str(exc)
    else:
        raise AcceptedInvalidSPInput(issue)


class LegacySPArgumentOrder(AssertionError):
    pass


@pytest.mark.xfail(strict=True, raises=LegacySPArgumentOrder, reason='R05-A: printout binds to n_molecules')
def test_sp_legacy_positional_api(tmp_path):
    frame, expected = synthetic_sp()
    analy = SPMD_analysis.__new__(SPMD_analysis)
    analy.dfs, analy.save_dir, analy.n_molecules = [frame], str(tmp_path), 32
    try:
        try:
            actual = analy.Solubility_Parameter(0, None, 2, 2, 1., 0., False, False)
        except ValueError as exc:
            if str(exc) == 'n_molecules must be a positive integer':
                raise LegacySPArgumentOrder(str(exc)) from exc
            raise
        assert actual == pytest.approx(sp_oracle(expected), rel=1e-6)
    finally:
        plt.close('all')


@pytest.mark.parametrize('n', [30, 31, 32, 100])
def test_sp_rerun_groups(molecule, tmp_path, n):
    import re
    from radonpy.core import poly
    from radonpy.sim import lammps
    from radonpy.sim.preset.sp import SPMD

    cell = poly.super_cell(molecule, n, 1, 1)
    preset = SPMD(cell, work_dir=str(tmp_path), idx=3)
    solver = lammps.LAMMPS(work_dir=str(tmp_path), check_lammps_package=False)
    solver.make_input(preset.rerun())
    script = (tmp_path/solver.input_file).read_text()
    groups = re.findall(r'^group (mol\d+) molecule (\d+)\s*$', script, re.MULTILINE)
    assert groups == [(f'mol{i}', str(i+1)) for i in range(min(n, 31))]
    assert len(groups)+1 <= 32
    thermo = set(re.findall(r'\bv_mol\d+_(?:evdw|ecoul|elong)_intra\b', script))
    assert thermo == {f'v_mol{i}_{component}_intra' for i in range(min(n, 31)) for component in COMPONENTS}


def test_sp_fractional_count_diagnostic(tmp_path, record_property):
    frame, expected = synthetic_sp()
    try:
        result = analyze_sp(frame, tmp_path, 32.5)
    except ValueError as exc:
        assert 'n_molecules' in str(exc)
        record_property('R05-D', 'rejected')
    else:
        assert result == pytest.approx(sp_oracle(expected), rel=1e-6)
        record_property('R05-D', 'truncated to 32; integer-only contract unresolved')

