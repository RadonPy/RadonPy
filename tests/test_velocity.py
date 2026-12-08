import numpy as np
import pytest
from radonpy.core import calc


@pytest.fixture(scope='module')
def velocity_samples():
    state = np.random.get_state()
    try:
        np.random.seed(8162)
        return {name: np.array([fn(300, 12.011) for _ in range(40000)])
                for name, fn in [('maxwell', calc.maxwell_velocity), ('gaussian', calc.gaussian_velocity)]}
    finally:
        np.random.set_state(state)


def test_maxwell_distribution(velocity_samples, record_property):
    v = velocity_samples['maxwell']
    sigma2 = 1.380649e-23 * 300 / (12.011 * 1.66053906660e-27) * 1e-10
    u = v / np.sqrt(sigma2)
    assert v.shape == (40000, 3) and np.isfinite(v).all()
    np.testing.assert_allclose(u.mean(axis=0), 0, atol=.03)
    moment = u.T @ u / len(u)
    kurtosis = np.mean(u**4, axis=0) / np.mean(u**2, axis=0)**2
    record_property('normalized_second_moment', moment.tolist())
    record_property('kurtosis', kurtosis.tolist())
    np.testing.assert_allclose(moment, np.eye(3), atol=.05)
    np.testing.assert_allclose(kurtosis, 3, atol=.15)


def test_gaussian_speed_and_direction(velocity_samples):
    v = velocity_samples['gaussian']
    speed = np.linalg.norm(v, axis=1)
    u = v / speed[:, None]
    sigma2 = 1.380649e-23 * 300 / (12.011 * 1.66053906660e-27) * 1e-10
    v0 = np.sqrt(3 * sigma2)
    np.testing.assert_allclose(u.mean(axis=0), 0, atol=.03)
    np.testing.assert_allclose(u.T @ u / len(u), np.eye(3)/3, atol=.02)
    scaled = v/np.sqrt(sigma2)
    np.testing.assert_allclose(scaled.T @ scaled / len(v), 1.01*np.eye(3), atol=.05)
    np.testing.assert_allclose([speed.mean()/v0, speed.std()/v0, np.mean(speed**2)/v0**2], [1, .1, 1.01], atol=.015)


@pytest.mark.parametrize('fn', [calc.maxwell_velocity, calc.gaussian_velocity], ids=['maxwell', 'gaussian'])
@pytest.mark.parametrize('temp,mass', [(0, 12), (300, 0)], ids=['zero-temperature', 'zero-mass'])
def test_zero_velocity(fn, temp, mass):
    np.testing.assert_array_equal(fn(temp, mass), np.zeros(3))


@pytest.mark.parametrize('fn', [calc.maxwell_velocity, calc.gaussian_velocity], ids=['maxwell', 'gaussian'])
def test_velocity_scaling(fn):
    state = np.random.get_state()
    try:
        np.random.seed(193)
        a = fn(300, 12)
        np.random.seed(193)
        b = fn(1200, 12)
        np.random.seed(193)
        c = fn(300, 48)
    finally:
        np.random.set_state(state)
    np.testing.assert_allclose(b, 2*a, rtol=1e-14)
    np.testing.assert_allclose(c, a/2, rtol=1e-14)

@pytest.mark.parametrize('kind', ['maxwell', 'gaussian'])
def test_mass_weighted_momentum_removal(kind, monkeypatch):
    from rdkit import Chem
    mol = Chem.RWMol()
    mol.AddAtom(Chem.Atom('H'))
    mol.AddAtom(Chem.Atom('C'))
    mol = mol.GetMol()
    masses = np.array([atom.GetMass() for atom in mol.GetAtoms()])
    inputs = np.arange(3*len(masses), dtype=float).reshape(-1, 3) + 1
    generated = iter(inputs.copy())
    monkeypatch.setattr(calc, kind + '_velocity', lambda temp, mass: next(generated))
    calc.set_velocity(mol, 300, d_type=kind)
    result = np.array([[a.GetDoubleProp(k) for k in ('vx', 'vy', 'vz')] for a in mol.GetAtoms()])
    expected = inputs - np.average(inputs, axis=0, weights=masses)
    np.testing.assert_allclose(result, expected, atol=1e-14)
    np.testing.assert_allclose((result*masses[:, None]).sum(axis=0), 0, atol=1e-13)


def test_maxwell_marginal_quantiles(velocity_samples):
    from scipy.stats import norm

    sigma = np.sqrt(1.380649e-23 * 300 / (12.011 * 1.66053906660e-27) * 1e-10)
    probabilities = [.05, .25, .5, .75, .95]
    quantiles = np.quantile(velocity_samples['maxwell'] / sigma, probabilities, axis=0)
    np.testing.assert_allclose(quantiles, np.repeat(norm.ppf(probabilities)[:, None], 3, axis=1), atol=.04)


@pytest.mark.parametrize('kind', ['maxwell', 'gaussian'])
def test_generated_velocities_have_zero_total_momentum(molecule, kind, seeded_random):
    calc.set_velocity(molecule, 300, d_type=kind)
    velocities = np.array([[a.GetDoubleProp(p) for p in ('vx', 'vy', 'vz')] for a in molecule.GetAtoms()])
    masses = np.array([a.GetMass() for a in molecule.GetAtoms()])
    assert np.unique(masses).size > 1
    assert velocities.shape == (len(masses), 3) and np.isfinite(velocities).all()
    momenta = velocities * masses[:, None]
    scale = np.linalg.norm(momenta, axis=1).sum()
    assert scale > 0
    assert np.linalg.norm(momenta.sum(axis=0)) <= 1e-12 * scale + 1e-15

