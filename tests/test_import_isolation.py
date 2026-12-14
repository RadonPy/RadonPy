import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("already_loaded", [False, True], ids=["fresh", "preloaded"])
def test_smiles_stereochemistry_in_fresh_python(tmp_path, already_loaded):
    script = """
import sys
from pathlib import Path
if sys.argv[2] == 'True':
    from rdkit.Chem import EnumerateStereoisomers
import radonpy
from radonpy.core import utils
assert Path(radonpy.__file__).resolve() == Path(sys.argv[1], 'radonpy', '__init__.py').resolve()
mol = utils.mol_from_smiles('*C(F)C(Cl)*')
assert mol.GetNumConformers() == 1 and mol.GetNumHeavyAtoms() == 4
assert sum(atom.GetChiralTag() != utils.Chem.ChiralType.CHI_UNSPECIFIED for atom in mol.GetAtoms()) >= 1
"""
    result = subprocess.run([sys.executable, "-c", script, str(ROOT), str(already_loaded)],
                            cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr

