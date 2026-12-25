"""Check that remove_atom keeps and renumbers angle data with angle_fix."""
from rdkit import Chem

from radonpy.core import utils


def _propane():
    """Propane with hydrogens: carbons are 0-2, hydrogens are 3-10."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCC"))
    mol.angles = {
        "0,1,2": utils.Angle(a=0, b=1, c=2, ff=None),
        "1,2,9": utils.Angle(a=1, b=2, c=9, ff=None),
        "1,2,10": utils.Angle(a=1, b=2, c=10, ff=None),
    }
    mol.dihedrals = {
        "3,0,1,2": utils.Dihedral(a=3, b=0, c=1, d=2, ff=None),
        "0,1,2,9": utils.Dihedral(a=0, b=1, c=2, d=9, ff=None),
        "0,1,2,10": utils.Dihedral(a=0, b=1, c=2, d=10, ff=None),
    }
    mol.impropers = {
        "1,0,2,6": utils.Improper(a=1, b=0, c=2, d=6, ff=None),
        "2,1,9,10": utils.Improper(a=2, b=1, c=9, d=10, ff=None),
    }
    return mol


def test_remove_atom_angle_fix_renumbers_angles_dihedrals_and_impropers():
    mol = utils.remove_atom(_propane(), 9, angle_fix=True)

    assert mol.GetNumAtoms() == 10
    # entries with the removed atom are dropped, atom 10 becomes atom 9
    assert sorted(mol.angles) == ["0,1,2", "1,2,9"]
    assert sorted(mol.dihedrals) == ["0,1,2,9", "3,0,1,2"]
    assert sorted(mol.impropers) == ["1,0,2,6"]

    moved = mol.angles["1,2,9"]
    assert (moved.a, moved.b, moved.c) == (1, 2, 9)
    moved = mol.dihedrals["0,1,2,9"]
    assert (moved.a, moved.b, moved.c, moved.d) == (0, 1, 2, 9)


def test_remove_atom_without_angle_fix_clears_angle_data():
    mol = utils.remove_atom(_propane(), 9)

    assert mol.GetNumAtoms() == 10
    assert mol.angles == {}
    assert mol.dihedrals == {}
    assert mol.impropers == {}
