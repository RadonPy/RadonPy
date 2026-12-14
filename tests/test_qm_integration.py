"""Run real Psi4 in a time-bounded subprocess to isolate its global state."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.qm
@pytest.mark.parametrize("calculation", ["properties", "sos"], ids=["small-hf", "small-sos"])
def test_psi4_wrappers(tmp_path, psi4_available, calculation, record_property):
    record_property("psi4", psi4_available)
    code = """
import math
from pathlib import Path
import sys
from radonpy.core import utils
from radonpy.sim import qm
import radonpy
assert Path(radonpy.__file__).resolve().parent.parent == Path(sys.argv[1])
mol = utils.mol_from_smiles('O')
resources = dict(omp=1, memory=1000, work_dir=str(Path.cwd()), tmp_dir=str(Path.cwd()))
if sys.argv[2] == 'properties':
    p = qm.sp_prop(mol, opt=True, opt_method='hf', opt_basis='sto-3g',
                   sp_method='hf', sp_basis='sto-3g', **resources)
    assert math.isfinite(p['qm_total_energy']) and p['qm_total_energy'] < 0
    q = qm.polarizability(mol, opt=False, polar_method='hf', polar_basis='sto-3g', **resources)
    assert math.isfinite(q['qm_polarizability']) and q['qm_polarizability'] > 0
else:
    q = qm.polarizability_sos(mol, opt=False, td_method='b3lyp', td_basis='sto-3g',
                             p_state=None, n_state=2, wavelength=[None, 589], **resources)
    assert math.isfinite(q['qm_polarizability_sos']) and q['qm_polarizability_sos'] > 0
    assert math.isfinite(q['qm_polarizability_sos_589'])
    assert Path('polarizability_sos_tddft.json').is_file()
"""
    cp = subprocess.run([sys.executable, "-c", code, str(ROOT), calculation], cwd=tmp_path,
                        env=dict(os.environ, PYTHONPATH=str(ROOT)), text=True,
                        capture_output=True, timeout=180)
    (tmp_path/"psi4.stdout").write_text(cp.stdout)
    (tmp_path/"psi4.stderr").write_text(cp.stderr)
    assert cp.returncode == 0, cp.stdout + cp.stderr

