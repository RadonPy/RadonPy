import numpy as np
import pytest
from radonpy.core import calc


def test_wrap_periodicity_and_non_destructive():
    rng = np.random.default_rng(729)
    original = rng.uniform(-200, 200, (100, 3))
    snapshot = original.copy()
    lo = np.array([-5., 2., -8.])
    length = np.array([10., 6., 11.])
    bounds = (5, -5, 8, 2, 3, -8)
    result = calc.wrap(original, *bounds)
    np.testing.assert_allclose(result, (original - lo) % length + lo)
    np.testing.assert_allclose(calc.wrap(original + rng.integers(-20, 21, original.shape)*length, *bounds), result, atol=1e-12)
    np.testing.assert_allclose(calc.wrap(result, *bounds), result)
    np.testing.assert_array_equal(original, snapshot)


def test_wrap_boundary_nonperiodic_and_cubic():
    coords = np.array([[22, -32, 101], [5, -5, 10]], dtype=float)
    np.testing.assert_allclose(calc.wrap_cubic(coords, 5), [[2, -2, 1], [-5, -5, 0]])
    np.testing.assert_allclose(calc.wrap(coords, 5, -5, None, None, 5, -5), [[2, -32, 1], [-5, -5, 0]])


@pytest.mark.parametrize('hi,lo', [(None, 0), (1, None), (0, 0), (-1, 0), (np.inf, 0), (np.nan, 0)])
def test_wrap_rejects_invalid_bounds(hi, lo):
    with pytest.raises(ValueError):
        calc.wrap(np.zeros((1, 3)), hi, lo, 1, 0, 1, 0)


def test_kabsch_reflection_and_rotation():
    a = np.array([[0.,0.,0.], [2.,0.,0.], [0.,3.,0.], [0.,0.,4.], [1.,2.,3.]])
    a -= a.mean(axis=0)
    b = a @ np.diag([-1.,1.,1.])
    s = np.linalg.svd(a.T @ b, compute_uv=False)
    expected = np.sqrt((np.sum(a*a)+np.sum(b*b)-2*(s[0]+s[1]-s[2]))/len(a))
    assert calc.rmsd(a, b) == pytest.approx(expected, abs=1e-12)
    rot = np.array([[0.,-1.,0.], [1.,0.,0.], [0.,0.,1.]])
    np.testing.assert_allclose(calc.fix_rot(a @ rot, a), a, atol=1e-12)
    assert calc.rmsd(a @ rot + [4, 8, -2], a) == pytest.approx(0, abs=1e-12)


def test_rectangular_angles():
    a = np.array([[2.,0.,0.], [0.,3.,0.]])
    b = np.array([[5.,0.,0.], [2.,2.,0.], [0.,-4.,0.]])
    np.testing.assert_allclose(calc.angle_vec_matrix(a, b), [[0,45,90], [90,45,180]], atol=1e-7)
    assert calc.angle_vec(a[0], b[1], rad=True) == pytest.approx(np.pi/4)

@pytest.mark.parametrize('half_length', [0, -5, np.inf, np.nan])
def test_invalid_cubic_half_length(half_length):
    with pytest.raises(ValueError, match='half-length'):
        calc.wrap_cubic(np.zeros((1, 3)), half_length)


def test_cubic_wrap_half_length_and_input():
    points = np.array([[22, -22, 32], [-32, 101, -101], [-5, 5, -15]])
    snapshot = points.copy()
    result = calc.wrap_cubic(points, 5)
    np.testing.assert_array_equal(result, [[2, -2, 2], [-2, 1, -1], [-5, -5, -5]])
    np.testing.assert_array_equal(result, calc.wrap(points, 5, -5, 5, -5, 5, -5))
    np.testing.assert_array_equal(points, snapshot)
    assert result.shape == points.shape and result.dtype.kind == 'f'


def test_rmsd_scalar_for_scaled_centered_coordinates():
    points = np.array([[1., 2., 3.], [-1., 0., 0.], [0., -2., 0.], [0., 0., -3.]])
    delta = points * .25
    value = calc.rmsd(points, points + delta)
    assert np.ndim(value) == 0
    assert value == pytest.approx(np.sqrt((delta**2).sum() / len(points)))


@pytest.mark.parametrize('direction,degrees', [([3, 0, 0], 0), ([2, 2, 0], 45),
                                             ([0, 4, 0], 90), ([-7, 0, 0], 180)])
def test_angle_units(direction, degrees):
    assert calc.angle_vec([2., 0., 0.], direction) == pytest.approx(degrees)
    assert calc.angle_vec([2., 0., 0.], direction, rad=True) == pytest.approx(np.deg2rad(degrees))


def test_angle_matrix_symmetry():
    points = [[2, 5, -1], [-3, 1, 4], [0, 2, 0]]
    angles = calc.angle_vec_matrix(points, points)
    np.testing.assert_allclose(angles, angles.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(angles), 0, atol=2e-6)
    assert np.all((angles >= 0) & (angles <= 180))

