"""Check pair scaling against RDKit shortest-path distances."""
import numpy as np
import pytest
from rdkit import Chem

from radonpy.core import calc
from radonpy.ff.gaff2 import GAFF2


@pytest.fixture(scope="module")
def forcefield():
    return GAFF2()


@pytest.mark.parametrize("smiles", [
    "C", "CC", "CCCC", "CC(C)CC", "CC(C)(C)C", "C1CC1", "C1CCC1", "C1CCCC1",
    "C1CCCCC1", "c1ccccc1", "c1ccc2ccccc2c1", "C1CC2CCC1C2", "C1CC1C",
    "COCCN", "CC(=O)O", "C=CCl", "[Na+]", "[NH4+].[Cl-]", "CCCC.COC",
])
@pytest.mark.parametrize("explicit_h", [False, True])
def test_special_pairs_and_matrices(smiles, explicit_h, forcefield):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    if explicit_h:
        mol = Chem.AddHs(mol)
    distances = Chem.GetDistanceMatrix(mol)
    n = mol.GetNumAtoms()
    charge = np.linspace(-.3, .4, n)
    epsilon = np.linspace(.1, .4, n)
    sigma = np.linspace(2, 4, n)
    for atom, q, e, s in zip(mol.GetAtoms(), charge, epsilon, sigma):
        for key, value in zip(("AtomicCharge", "ff_epsilon", "ff_sigma"), (q, e, s)):
            atom.SetDoubleProp(key, float(value))
    expected_charge = np.outer(charge, charge)
    expected_epsilon = np.sqrt(np.outer(epsilon, epsilon))
    expected_sigma = (sigma[:, None] + sigma[None, :]) / 2
    for distance, suffix in enumerate((12, 13, 14), 1):
        mask = distances == distance
        expected_charge[mask] *= getattr(forcefield.param, f"c_c{suffix}")
        expected_epsilon[mask] *= getattr(forcefield.param, f"lj_c{suffix}")
    expected_matrices = (expected_charge, expected_epsilon, expected_sigma)
    for individual_first in (False, True):
        fresh = Chem.Mol(mol)
        assert not hasattr(fresh, "atoms12")
        if individual_first:
            separate = (calc.set_charge_matrix(fresh, forcefield), *calc.set_lj_matrix(fresh, forcefield))
            combined = calc.set_charge_lj_matrix(fresh, forcefield)
        else:
            combined = calc.set_charge_lj_matrix(fresh, forcefield)
            separate = (calc.set_charge_matrix(fresh, forcefield), *calc.set_lj_matrix(fresh, forcefield))
        for _ in range(2):
            assert calc.set_special_bonds(fresh)
            for distance, suffix in enumerate((12, 13, 14), 1):
                for i, partners in enumerate(getattr(fresh, f"atoms{suffix}")):
                    expected = set(np.flatnonzero(distances[i] == distance))
                    assert len(partners) == len(set(partners))
                    assert set(partners) == expected, f"shortest distance {distance}, atom {i}"
        for matrix_set in (combined, separate, (fresh.charge_matrix, fresh.lj_epsilon_matrix, fresh.lj_sigma_matrix)):
            for actual, expected in zip(matrix_set, expected_matrices):
                assert actual.shape == (n, n) and np.isfinite(actual).all()
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
                np.testing.assert_array_equal(actual, actual.T)

