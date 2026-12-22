import itertools
import numpy as np
import pytest
from rdkit import Chem
from radonpy.core import calc, poly, utils


@pytest.mark.parametrize('conf_id', [0, 1])
def test_polymerize_mols_connects_selected_conformer(conf_id):
    from rdkit.Chem import AllChem, rdMolTransforms

    monomer = utils.mol_from_smiles('*CCCC*')
    AllChem.EmbedMultipleConfs(monomer, numConfs=2, randomSeed=2026)
    chain = poly.polymerize_mols(monomer, 3, confId=conf_id, bond_length=1.6)

    conf = chain.GetConformer(conf_id)
    lengths = [rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
               for b in chain.GetBonds() if b.HasProp('new_bond')]
    assert lengths == pytest.approx([1.6, 1.6])


@pytest.mark.parametrize('counts', [(1, 1, 1), (2, 3, 4)], ids=['identity', 'rectangular-24'])
def test_supercell_bounds_translations_and_density(molecule, counts):
    molecule.cell = utils.Cell(5, -5, 8, 2, 3, -8)
    conf = molecule.GetConformer()
    for key in ('cell_dx', 'cell_dy', 'cell_dz'):
        if conf.HasProp(key):
            conf.ClearProp(key)
    original = conf.GetPositions().copy()
    bounds = molecule.cell.to_dict()
    result = poly.super_cell(molecule, *counts)
    factor = np.prod(counts)
    assert result.GetNumAtoms() == molecule.GetNumAtoms()*factor
    assert result.GetNumBonds() == molecule.GetNumBonds()*factor
    assert len(Chem.GetMolFrags(result)) == len(Chem.GetMolFrags(molecule))*factor
    assert result.cell.xlo == -5 and result.cell.ylo == 2 and result.cell.zlo == -8
    np.testing.assert_allclose([result.cell.dx, result.cell.dy, result.cell.dz], np.array([10, 6, 11])*counts)
    assert result.cell.volume == pytest.approx(660*factor)
    density = sum(a.GetMass() for a in molecule.GetAtoms())/(660e-24*6.02214076e23)
    assert calc.mol_density(result) == pytest.approx(density, rel=1e-6)
    expected = sorted(tuple(np.array([i, j, k])*[10, 6, 11]) for i, j, k in itertools.product(*(range(n) for n in counts)))
    coords = result.GetConformer().GetPositions().reshape((factor, molecule.GetNumAtoms(), 3))
    shifts = sorted(tuple(np.round(block[0]-original[0], 9)) for block in coords)
    assert shifts == expected
    for block in coords:
        np.testing.assert_allclose(block-block[0], original-original[0], atol=1e-12)
    np.testing.assert_array_equal(conf.GetPositions(), original)
    assert molecule.cell.to_dict() == bounds

def molecule_at(smiles, coordinates):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(coordinates):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    return mol


def test_amorphous_rotation_isotropy(monkeypatch, seeded_random, record_property):
    # Capture proposals at the collision boundary. Allow only one addition per
    # call so the actual RDKit molecule does not grow with the sample count.
    from scipy.spatial.transform import Rotation

    reference = np.array([[0., 0., 0.], [4., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
    mol = molecule_at('CCCC', reference)
    seed_cell = molecule_at('[Na+]', [[0., 0., 0.]])
    seed_cell.cell = utils.Cell(10, -10, 10, -10, 10, -10)
    rng = np.random.RandomState(841)
    original_random = Rotation.random

    class SeededRotation:
        @staticmethod
        def random():
            return original_random(random_state=rng)

    rotations = []

    def accept(_cell, coordinates, **kwargs):
        rotations.append((coordinates[1:] - coordinates[0]) / np.array([4, 2, 1])[:, None])
        return True

    monkeypatch.setattr(poly, 'Rotation', SeededRotation)
    monkeypatch.setattr(poly, 'check_3d_structure_cell', accept)
    for _ in range(2200):
        poly.amorphous_cell(mol, 1, cell=seed_cell, density=None, restart_flag=True)
    axes = np.asarray(rotations)
    np.testing.assert_allclose(axes.mean(axis=0), 0, atol=.04)
    tensor = np.einsum('nai,naj->aij', axes, axes) / len(axes)
    record_property('orientation_tensor', tensor.tolist())
    np.testing.assert_allclose(tensor, np.repeat((np.eye(3) / 3)[None], 3, axis=0), atol=.04)
    np.testing.assert_allclose(np.linalg.det(axes), 1, atol=1e-12)
    np.testing.assert_allclose(axes @ axes.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), axes.shape), atol=1e-12)


@pytest.mark.parametrize('generator', [poly.amorphous_cell, poly.nematic_cell])
def test_small_cell_preserves_geometry(generator, seeded_random):
    from scipy.spatial.distance import pdist
    from scipy.spatial.transform import Rotation

    xyz = Rotation.from_rotvec([.6, -.4, .7]).apply([[0, 0, 0], [2.5, 0, 0], [.2, 1.2, 0], [.3, .3, .7]])
    mol = molecule_at('CCCC', xyz)
    cell = generator(mol, 3, density=.2, threshold=.7, retry=1, retry_step=60)
    assert cell.GetNumAtoms() == 12 and cell.GetNumBonds() == 9
    assert len(Chem.GetMolFrags(cell)) == 3
    lo = np.array([cell.cell.xlo, cell.cell.ylo, cell.cell.zlo])
    hi = np.array([cell.cell.xhi, cell.cell.yhi, cell.cell.zhi])
    assert np.all(hi > lo)
    for block in cell.GetConformer().GetPositions().reshape(3, 4, 3):
        assert np.isfinite(block).all()
        assert np.all((lo <= block.mean(axis=0)) & (block.mean(axis=0) < hi))
        np.testing.assert_allclose(pdist(block), pdist(xyz), atol=1e-12)
        assert np.linalg.det(block[1:]-block[0]) == pytest.approx(np.linalg.det(xyz[1:]-xyz[0]))
        if generator is poly.nematic_cell:
            centered = block - block.mean(axis=0)
            _, _, axes = np.linalg.svd(centered)
            np.testing.assert_allclose(np.abs(axes[0]), [1, 0, 0], atol=1e-10)


@pytest.fixture
def planar_ring():
    return molecule_at('C1CC1', [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])


@pytest.mark.parametrize('reverse', [False, True], ids=['existing-ring', 'added-ring'])
@pytest.mark.parametrize('endpoints,clear', [
    ([[0., 0., -1.], [0., 0., 1.]], False),
    ([[2., 0., -1.], [2., 0., 1.]], True),
    ([[0., 0., 1.], [0., 0., 2.]], True),
    ([[-1., 0., 1.], [1., 0., 1.]], True),
], ids=['through-center', 'outside', 'above', 'parallel'])
def test_segment_ring_intersection(planar_ring, endpoints, clear, reverse):
    bond = molecule_at('CC', endpoints)
    first, second = (bond, planar_ring) if reverse else (planar_ring, bond)
    actual, _, _ = poly.check_3d_bond_ring_intersection(
        first, mon=second, mon_coord=second.GetConformer().GetPositions(), wrap=None, mp=0)
    assert bool(actual) is clear


@pytest.mark.parametrize('reverse', [False, True])
def test_single_ion_and_ring(planar_ring, reverse):
    ion = molecule_at('[Na+]', [[0., 0., 0.]])
    first, second = (ion, planar_ring) if reverse else (planar_ring, ion)
    actual, _, _ = poly.check_3d_bond_ring_intersection(
        first, mon=second, mon_coord=second.GetConformer().GetPositions(), mp=0)
    assert actual


@pytest.mark.parametrize('generator', [poly.amorphous_cell, poly.nematic_cell])
def test_ring_check_enabled(planar_ring, generator, seeded_random):
    result = generator(planar_ring, 3, density=.1, threshold=.5, retry=1, retry_step=60,
                       check_bond_ring_intersection=True, mp=0)
    assert len(Chem.GetMolFrags(result)) == 3
    assert result.GetNumBonds() == 9

