import pytest

from radonpy.core import poly, utils


@pytest.mark.parametrize('backbone_smiles, sites, degree', [
    ('CC([2*])C', 1, 6),
    ('[2*]CCC[2*]', 2, 1),
])
def test_branch_polymerization_uses_scalar_degree(backbone_smiles, sites, degree):
    backbone = utils.mol_from_smiles(backbone_smiles)
    monomer = utils.mol_from_smiles('*CC*')

    branched = poly.branch_polymerization_rw(backbone, monomer, degree)

    assert branched.GetNumHeavyAtoms() == (
        backbone.GetNumHeavyAtoms() + sites * degree * monomer.GetNumHeavyAtoms()
    )
