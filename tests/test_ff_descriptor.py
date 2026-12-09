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
    