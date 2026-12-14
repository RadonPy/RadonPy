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

def test_two_site_labels_select_different_monomers(seeded_random):
    from rdkit import Chem

    backbone = utils.mol_from_smiles("CC([2*])C([3*])C")
    before = Chem.MolToMolBlock(backbone)
    branches = [utils.mol_from_smiles("*CC*"), utils.mol_from_smiles("*CO*")]
    branched = poly.branch_polymerization_rw(backbone, branches, 2, position=[2, 3],
                                             ds=[[1., 0.], [0., 1.]])
    assert branched.GetNumHeavyAtoms() == backbone.GetNumHeavyAtoms() + 8
    assert sum(a.GetSymbol() == "O" for a in branched.GetAtoms()) == 2
    assert not any(a.GetAtomicNum() == 0 for a in branched.GetAtoms())
    assert len(Chem.GetMolFrags(branched)) == 1
    assert all(b.GetBondType() == Chem.BondType.SINGLE for b in branched.GetBonds())
    assert Chem.MolToMolBlock(backbone) == before


@pytest.mark.parametrize("distribution,n", [("uniform", [2, 3]), ("normal", [2, 0])])
def test_branch_degree_distribution_parameters(distribution, n, seeded_random):
    backbone = utils.mol_from_smiles("[2*]CCC[2*]")
    branch = utils.mol_from_smiles("*CC*")
    result = poly.branch_polymerization_rw(backbone, branch, n, n_dist=distribution)
    assert result.GetNumHeavyAtoms() == 11
