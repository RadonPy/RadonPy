import numpy as np
import pandas as pd
import pytest

from radonpy.sim.preset.tc import NEMD_Langevin_Analyze, NEMD_MP_Analyze


def write_profile(path, coords, temperatures):
    lines = ['# Chunk averages', '# Timestep Number-of-chunks Total-count',
             '# Chunk Coord1 Ncount temp']
    for step, values in enumerate(temperatures):
        lines.append(f'{step} {len(coords)} {5*len(coords)}')
        lines.extend(f'{i} {x:.15g} 5 {temp:.15g}'
                     for i, (x, temp) in enumerate(zip(coords, values), 1))
    path.write_text('\n'.join(lines) + '\n')


@pytest.mark.parametrize('factors, expected_rate, expected_check', [
    ([0, 0, 0, 0], 1.0, True),
    ([0, 1, 0, -1], 0.5, True),
    ([1, 0, -1, 0], 0.5, True),
    ([1, -1, 1, -1], 0.0, True),
    ([1, 1, 1, 1], 0.0, False),
], ids=[
    'all-good',
    'good-first',
    'bad-first',
    'all-bad-cancelled',
    'all-bad-persistent',
])
def test_mp_frame_acceptance(
    tmp_path, factors, expected_rate,
    expected_check, record_property
):
    coord = np.arange(20) / 20
    base = 300 + 200 * np.abs(coord - .5)
    noise = 80 * np.where(np.arange(20) % 2, 1, -1)

    profile = tmp_path / 'slab.profile'
    write_profile(
        profile, coord,
        [base + k * noise for k in factors]
    )

    analyze = NEMD_MP_Analyze.__new__(NEMD_MP_Analyze)
    result = analyze.get_Tgrad_twoway(
        profile, 100, init=0, threshold_rate=.75
    )

    record_property('Tgrad_rate', result['Tgrad_rate'])

    assert result['Tgrad_rate'] == expected_rate
    assert bool(result['Tgrad_check']) is expected_check


@pytest.mark.parametrize('method,save', [('mp', False), ('langevin', False), ('langevin', True)])
def test_tc_units_and_outputs(tmp_path, method, save):
    cls = NEMD_MP_Analyze if method == 'mp' else NEMD_Langevin_Analyze
    profile = tmp_path/'slab.profile'
    log = tmp_path/'thermo.log'
    coord = np.arange(20) / 20
    base = 300 + 200 * (np.abs(coord - .5) if method == 'mp' else coord)
    perturbations = np.arange(1., 21.) / 10
    temperatures = np.array([base + k*perturbations for k in (-1, 0, 1)])
    write_profile(profile, coord, temperatures)
    lines = ['Per MPI rank memory allocation', 'Step Time Lx v_heatflux v_heatfin v_heatfout']
    lines.extend(f'{i} {i*100} 100 {i*.004} {-i*.003} {i*.005}' for i in range(3))
    log.write_text('\n'.join([*lines, 'Loop time of 1']) + '\n')
    analyze = cls(log_file=str(log), tprof_file=str(profile))
    assert analyze.calc_tc(init=0, tschunk=1, save=save, save_name='custom') == pytest.approx(2)
    assert analyze.Tgrad_data['Tgrad_check']
    assert analyze.Tgrad_data['Tgrad'] == pytest.approx(2e10)
    assert analyze.Qgrad_data['Qgrad'] == pytest.approx(4e10)
    if method == 'langevin':
        assert analyze.Qgrad_data['Qgrad_in'] == pytest.approx(3e10)
        assert analyze.Qgrad_data['Qgrad_out'] == pytest.approx(5e10)
        cols = [f'T_SD_{i}' for i in range(18)]
        assert [c for c in analyze.conv_df if c.startswith('T_SD_') and c != 'T_SD_max'] == cols
        np.testing.assert_allclose(analyze.conv_df[cols], temperatures[:, 1:-1].std(axis=0, ddof=1)[None])
    if save:
        out = tmp_path/'custom'
        for name in ('Tgrad_mean.png', 'Qgrad.png', 'tc_prop_data.csv', 'tc_conv_data.csv'):
            assert (out/name).stat().st_size > 0
        frame = pd.read_csv(out/'tc_conv_data.csv')
        assert len(frame) == 1
        np.testing.assert_allclose(frame[cols], analyze.conv_df[cols])
        assert pd.read_csv(out/'tc_prop_data.csv')['thermal_conductivity'].iat[0] == pytest.approx(2)
    else:
        assert set(tmp_path.iterdir()) == {profile, log}

