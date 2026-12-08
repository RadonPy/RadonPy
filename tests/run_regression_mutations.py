"""Run the required regressions against isolated source copies."""
from pathlib import Path
import difflib
import os
import shutil
import subprocess
import sys
import tempfile


MUTATIONS = [
    ('MUT-01', 'core/calc.py', 'return np.random.normal(\n        loc=0.0,\n        scale=sigma,\n        size=3\n    )',
     'speed = np.linalg.norm(np.random.normal(0, sigma, 3))\n    theta, phi = np.random.uniform(0, 2*np.pi, 2)\n    return speed*np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])',
     'test_velocity.py::test_maxwell_distribution'),
    ('MUT-02', 'core/calc.py', 'wcoord[:, i] = np.mod(\n            wcoord[:, i] - lo, length\n        ) + lo',
     'wcoord[:, i] = np.where(wcoord[:, i] >= hi, wcoord[:, i] - length, np.where(wcoord[:, i] < lo, wcoord[:, i] + length, wcoord[:, i]))',
     'test_calc_geometry.py::test_wrap_periodicity_and_non_destructive'),
    ('MUT-03', 'core/poly.py', 'rot = Rotation.random()\n                mol_coord_c = rot.apply(mol_coord[m])',
     "from scipy.spatial.transform import Rotation as EulerRotation\n                mol_coord_c = EulerRotation.from_euler('xyz', rot).apply(mol_coord[m])",
     'test_poly_cell.py::test_amorphous_rotation_isotropy'),
    ('MUT-04', 'core/poly.py', 'zcell.cell.xlo + lx*x', 'lx*x',
     'test_poly_cell.py::test_supercell_bounds_translations_and_density[rectangular-24]'),
    ('MUT-05', 'sim/preset/sp.py', "*factor/n_total", "*factor/n_sample",
     'test_sp_analysis.py::test_sp_sampled_molecules_and_time_average[volume-0-None]'),
    ('MUT-06', 'sim/preset/tc.py', '        for i in range(n_data):\n            grad1',
     '        OK_i = False\n        for i in range(n_data):\n            grad1',
     'test_tc_analysis.py::test_mp_frame_acceptance[good-first]'),
    ('MUT-07', 'sim/lammps.py', '                os.rename(path, backup)', '                pass',
     'test_lammps_io.py::test_run_checks_current_outputs[IO-03]'),
]


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    for label, target, old, new, node in MUTATIONS:
        with tempfile.TemporaryDirectory(prefix='radonpy-mutation-') as folder:
            work = Path(folder)
            for name in ('radonpy', 'tests'):
                shutil.copytree(root/name, work/name, ignore=shutil.ignore_patterns('__pycache__'))
            source = work/'radonpy'/target
            before = source.read_text(encoding='utf-8')
            assert old in before, label
            after = before.replace(old, new, 3 if label == 'MUT-05' else 1)
            if label == 'MUT-05':
                after = after.replace('Vm = V * const.NA / n_total', 'Vm = V * const.NA / n_sample', 1)
            if label == 'MUT-06':
                after = after.replace('OK_i = (\n                r21', 'OK_i = OK_i or (\n                r21', 1)
            (output/f'{label}.diff').write_text(''.join(difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), fromfile=target, tofile=target)), encoding='utf-8')
            codes = []
            for phase in ('current', 'mutated'):
                if phase == 'mutated':
                    source.write_text(after, encoding='utf-8')
                env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE='1')
                cache = work/'radonpy'
                cmd = [sys.executable, '-c', "import pathlib, sys, radonpy, pytest; "
                       "p=pathlib.Path(radonpy.__file__).resolve(); print(p, flush=True); "
                       "assert p.is_relative_to(pathlib.Path(sys.argv[1])); "
                       "sys.exit(pytest.main(sys.argv[2:]))", str(cache), 'tests/'+node, '-q', '--tb=short']
                run = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=60)
                (output/f'{label}-{phase}.log').write_text(f'{node}\nexit={run.returncode}\n'+run.stdout+run.stderr,
                                                          encoding='utf-8')
                codes.append(run.returncode)
            assertion = any(s in run.stdout for s in ('AssertionError', 'E   assert', 'DID NOT RAISE'))
            detected = codes == [0, 1] and assertion and '1 failed' in run.stdout
            failed |= not detected
            print(label, node, *codes, 'DETECTED' if detected else 'UNVERIFIED', flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())

