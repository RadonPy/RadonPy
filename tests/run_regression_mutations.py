"""Run the required regressions against isolated source copies."""
from pathlib import Path
import difflib
import os
import shutil
import subprocess
import sys
import tempfile
import argparse
import hashlib
import json
import time
from xml.etree import ElementTree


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
    ('MUT-08', 'core/poly.py', 'np.full(len(func_array), n)', 'np.full(n, len(func_array))',
     'test_branch_polymer.py::test_branch_polymerization_uses_scalar_degree[CC([2*])C-1-6]'),
    ('MUT-09', 'core/utils.py',
     'from rdkit.Chem.EnumerateStereoisomers import (\n    EnumerateStereoisomers,\n    StereoEnumerationOptions,\n)\n',
     '', 'test_import_isolation.py::test_smiles_stereochemistry_in_fresh_python[fresh]'),
    ('MUT-10', 'core/calc.py', 'atoms14.append(idx)', 'atoms14.append(pb.GetIdx())',
     'test_special_bonds.py::test_special_pairs_and_matrices[False-CCCC]'),
    ('MUT-11', 'core/calc.py',
     'if idx == p.GetIdx():\n                        continue\n                    if idx in atoms12 or idx in atoms13:',
     'if idx in atoms12 or idx in atoms13:',
     'test_special_bonds.py::test_special_pairs_and_matrices[False-C1CC1]'),
    ('MUT-12', 'sim/qm.py', "ri_data['refractive_index_sos'] =",
     "ri_data['refractive_index_sos_%i' % int(l)] =",
     'test_optical_properties.py::test_sos_mixture_wavelength_mapping[None]'),
    ('MUT-13', 'sim/qm.py', 'save_dir = work_dir', 'save_dir = os.getcwd()',
     'test_optical_properties.py::test_sos_json_destination[work]'),
    ('MUT-14', 'sim/qm.py', "n_486 = ri_data['refractive_index_sos_486']",
     "n_486 = ri_data['refractive_index_sos_656'] + (ri_data['refractive_index_sos_656'] - ri_data['refractive_index_sos_486'])",
     'test_optical_properties.py::test_abbe_independent_wavelengths'),
    ('MUT-15', 'ff/descriptor.py',
     'mass, charge, epsilon, sigma, k_bond, r0, k_ang, theta0, k_dih = descobj.get_param_list(mol, ignoreH=ignoreH)',
     'mass, charge, epsilon, sigma, k_bond, r0, k_ang, theta0, k_dih = descobj.get_param_list(mol, ignoreH=False)',
     'test_ff_descriptor.py::test_get_param_mp[True-False]'),
    ('MUT-16', 'sim/preset/tc.py',
     "# The INTEL pair implementation does not provide per-atom stress.\n        intel = 'off'",
     "# Emulate a preset incorrectly forwarding the requested accelerator.",
     'test_emd_gk_input.py::test_gk_disables_unsupported_accelerators[False]'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="+", choices=[item[0] for item in MUTATIONS])
    parser.add_argument("--without-psi4", action="store_true", help="Block Psi4 and the ordinary QM module in pytest children")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    failed = False
    summary = []
    for label, target, old, new, node in MUTATIONS:
        if args.only and label not in args.only:
            continue
        with tempfile.TemporaryDirectory(prefix='radonpy-mutation-') as folder:
            work = Path(folder)
            for name in ('radonpy', 'tests'):
                shutil.copytree(root/name, work/name, ignore=shutil.ignore_patterns('__pycache__'))
            source = work/'radonpy'/target
            before = source.read_text(encoding='utf-8')
            source_hash = hashlib.sha256((root/'radonpy'/target).read_bytes()).hexdigest()
            count = before.count(old)
            item = {"id": label, "target": target, "nodeid": node, "source_hash": source_hash, "matches": count}
            summary.append(item)
            if count != (3 if label == 'MUT-05' else 1):
                item["status"] = "UNVERIFIED"
                print(label, "UNVERIFIED", f"{count} patch matches")
                failed = True
                continue
            after = before.replace(old, new, 3 if label == 'MUT-05' else 1)
            if label == 'MUT-05':
                after = after.replace('Vm = V * const.NA / n_total', 'Vm = V * const.NA / n_sample', 1)
            if label == 'MUT-06':
                after = after.replace('OK_i = (\n                r21', 'OK_i = OK_i or (\n                r21', 1)
            (output/f'{label}.diff').write_text(''.join(difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), fromfile=target, tofile=target)), encoding='utf-8')
            codes = []
            item["runs"] = []
            outcomes = []
            for phase in ('current', 'mutated'):
                if phase == 'mutated':
                    source.write_text(after, encoding='utf-8')
                env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE='1')
                cache = work/'radonpy'
                report = output/f'{label}-{phase}.xml'
                blocker = """
import sys
from importlib.abc import MetaPathFinder
class BlockQM(MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'psi4' or fullname.startswith('psi4.'):
            raise ModuleNotFoundError('Psi4 blocked for mutation', name=fullname)
        if fullname == 'radonpy.sim.qm':
            raise AssertionError('Mutation unexpectedly imported the ordinary QM module')
sys.meta_path.insert(0, BlockQM())
print('Psi4-blocked regression', flush=True)
""" if args.without_psi4 else ""
                cmd = [sys.executable, '-c', blocker+"import pathlib, sys, radonpy, pytest; "
                       "p=pathlib.Path(radonpy.__file__).resolve(); print(p, flush=True); "
                       "assert p.is_relative_to(pathlib.Path(sys.argv[1])); "
                       "sys.exit(pytest.main(sys.argv[2:]))", str(cache), 'tests/'+node, '-q', '--tb=short',
                       f'--junitxml={report}']
                start = time.monotonic()
                try:
                    run = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True,
                                         encoding='utf-8', errors='replace', timeout=90)
                except subprocess.TimeoutExpired as exc:
                    run = subprocess.CompletedProcess(cmd, 124, '', str(exc))
                (output/f'{label}-{phase}.log').write_text(f'{node}\nexit={run.returncode}\n'+run.stdout+run.stderr,
                                                          encoding='utf-8')
                codes.append(run.returncode)
                item["runs"].append(dict(phase=phase, exit_code=run.returncode, seconds=time.monotonic()-start,
                                         command=cmd, psi4_blocked=args.without_psi4))
                cases = list(ElementTree.parse(report).iter("testcase")) if report.exists() else []
                if len(cases) != 1 or cases[0].get("name") != node.split("::")[1]:
                    outcomes.append("UNVERIFIED")
                    continue
                case = cases[0]
                failure = case.find("failure")
                expected = {"MUT-12": ("TypeError",), "MUT-07": ("DID NOT RAISE",)}.get(
                    label, ("AssertionError", "assert "))
                if failure is not None:
                    trace = failure.get("message", "") + (failure.text or "")
                    outcomes.append("EXPECTED_FAIL" if any(marker in trace for marker in expected) else "WRONG_FAIL")
                elif case.find("error") is not None or case.find("skipped") is not None:
                    outcomes.append("UNVERIFIED")
                else:
                    outcomes.append("PASS")
            assert hashlib.sha256((root/'radonpy'/target).read_bytes()).hexdigest() == source_hash
            detected = codes == [0, 1] and outcomes == ["PASS", "EXPECTED_FAIL"]
            failed |= not detected
            item["status"] = "DETECTED" if detected else "UNVERIFIED"
            item["outcomes"] = outcomes
            print(label, node, *codes, 'DETECTED' if detected else 'UNVERIFIED', flush=True)
    (output/"mutation-summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())

