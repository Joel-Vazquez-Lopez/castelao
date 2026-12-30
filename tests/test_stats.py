import warnings

import numpy as np
import pytest

from layermap.stats import agreement, bootstrap_ci, contrast_score, normalize, split_half

RNG = np.random.default_rng(1)
DS = RNG.normal(1.0, 0.3, size=(40, 5))
DC = RNG.normal(0.2, 0.3, size=(40, 5))


def test_contrast_score():
    out = contrast_score(np.array([[1.0, 0.0], [3.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 1.0]]))
    assert np.allclose(out, [2.0, -1.0])


def test_ci_contains_mean():
    lo, hi = bootstrap_ci(DS, DC)
    mean = contrast_score(DS, DC)
    assert lo.shape == hi.shape == (5,)
    assert np.all(lo <= mean) and np.all(mean <= hi)


def test_ci_seeded():
    a = bootstrap_ci(DS, DC, n_boot=200, seed=3)
    b = bootstrap_ci(DS, DC, n_boot=200, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_split_half_perfect():
    row = np.array([0.1, 0.5, 0.9, 1.4, 2.0])
    same = np.tile(row, (10, 1))
    assert split_half(same, np.zeros_like(same)) == pytest.approx(1.0)


def test_normalize_zero_safe():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(normalize(np.zeros(4)), np.zeros(4))
    assert np.allclose(normalize(np.array([-2.0, 1.0])), [-1.0, 0.5])


def test_agreement_inverse():
    assert agreement(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == pytest.approx(-1.0)
