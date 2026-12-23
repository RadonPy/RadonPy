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



@pytest.mark.qm
@pytest.mark.parametrize("ignore", [True, False], ids=["ignore", "raise"])
def test_optimize_max_dynamic_level(tmp_path, psi4_available, ignore, record_property):
    record_property("psi4", psi4_available)
    code = """
import sys
import numpy as np
from radonpy.core import utils
from radonpy.sim.psi4_wrapper import Psi4w
import optking
from optking.exceptions import AlgError

# Make optking fail every step from the third one, so it runs out of dynamic levels
manager = sys.modules['optking.optimize'].OptimizationManager
take_step = manager.take_step
steps = []
def failing_step(self, *args, **kwargs):
    steps.append(1)
    if len(steps) >= 3:
        raise AlgError('forced step failure')
    return take_step(self, *args, **kwargs)
manager.take_step = failing_step

mol = utils.mol_from_smiles('O')
start = mol.GetConformer(0).GetPositions()
psi4mol = Psi4w(mol, omp=1, memory=1000, method='hf', basis='sto-3g', work_dir='.', tmp_dir='.')
if sys.argv[1] == 'True':
    energy, coord = psi4mol.optimize(ignore_conv_error=True)
    assert np.isfinite(energy) and energy < 0
    assert not np.allclose(coord, start)
    assert np.allclose(coord, psi4mol.mol.GetConformer(0).GetPositions())
else:
    try:
        psi4mol.optimize()
    except utils.RadonPyError as e:
        assert 'Maximum dynamic_level reached' in str(e)
    else:
        raise AssertionError('optimize did not raise')
assert psi4mol.error_flag
"""
    cp = subprocess.run([sys.executable, "-c", code, str(ignore)], cwd=tmp_path,
                        env=dict(os.environ, PYTHONPATH=str(ROOT)), text=True,
                        capture_output=True, timeout=180)
    assert cp.returncode == 0, cp.stdout + cp.stderr
