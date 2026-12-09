import numpy as np
import pytest

from radonpy.ff.gaff2 import GAFF2
from radonpy.ff.descriptor import FF_descriptor


@pytest.mark.parametrize("polar", [True, False])
@pytest.mark.parametrize("ignoreH", [True, False])
def test_get_param_mp(polar, ignoreH):

    desc = FF_descriptor(GAFF2(), polar=polar)

    params, failed = desc.get_param_mp(
        ['CCCC', 'invalid(', 'CCO'],
        mp=2,
        ignoreH=ignoreH
    )

    n_features = 10 if polar else 9

    assert params.shape[:2] == (2, n_features)
    assert failed.tolist() == ['invalid(']

    counts = np.isfinite(params[:, 0, :]).sum(axis=1)

    expected = [4, 3] if ignoreH else [14, 9]

    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("polar", [True, False])
def test_get_param_mp_empty(polar):

    desc = FF_descriptor(GAFF2(), polar=polar)

    params, failed = desc.get_param_mp([], mp=1)

    n_features = 10 if polar else 9

    assert params.shape == (0, n_features, 0)
    assert failed.size == 0


@pytest.mark.parametrize("polar", [True, False])
def test_get_param_mp_all_failed(polar):

    desc = FF_descriptor(GAFF2(), polar=polar)

    params, failed = desc.get_param_mp(
        ['invalid('], mp=1
    )

    n_features = 10 if polar else 9

    assert params.shape == (0, n_features, 1)
    assert failed.tolist() == ['invalid(']


def test_step_scalar_and_boundaries():
    desc = FF_descriptor(GAFF2())

    lower = desc.Step(-0.5, 0.0, sigma=0.5)
    upper = desc.Step(0.5, 0.0, sigma=0.5)

    assert isinstance(lower, np.ndarray) and lower.shape == ()
    assert isinstance(upper, np.ndarray) and upper.shape == ()
    assert lower.item() == 0
    assert upper.item() == 1
    assert desc.Step(0.0625, 0.0).item() == 1
    assert desc.Step(0.125, 0.0).item() == 0


def test_step_vector():
    desc = FF_descriptor(GAFF2())
    observed = desc.Step(np.array([-0.5, -0.25, 0.0, 0.5, 0.75]), 0.0, sigma=0.5)
    np.testing.assert_array_equal(observed, [0, 1, 1, 1, 0])


def test_step_broadcast():
    desc = FF_descriptor(GAFF2())
    observations = np.array([[0.0, 0.5, 1.0]])
    centers = np.array([[0.0], [0.5], [1.0]])

    observed = desc.Step(observations, centers, sigma=0.5)

    np.testing.assert_array_equal(observed, [[1, 1, 0], [0, 1, 1], [0, 0, 1]])


@pytest.mark.parametrize(
    ("weights", "expected"),
    [(None, [2 / 3, 2 / 3, 1 / 3]), ([1, 2, 5], [3 / 8, 7 / 8, 5 / 8])],
    ids=["unweighted", "weighted"],
)
def test_step_kernel_mean(weights, expected):
    desc = FF_descriptor(GAFF2())
    observations = np.array([0.0, 0.5, 1.0])
    centers = np.array([0.0, 0.5, 1.0])

    observed = desc.kernel_mean(observations, desc.Step, centers, weights=weights, sigma=0.5)

    np.testing.assert_allclose(observed, expected)
