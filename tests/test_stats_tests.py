"""Known-input tests for src/stats_tests.py (no data files needed)."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stats_tests import bmp_test, corrado_test, stars  # noqa: E402


def test_bmp_matches_hand_calculation():
    # mean 2, sd 1, n 3  ->  t = 2 / (1 / sqrt(3)) = 2*sqrt(3)
    t, p = bmp_test([1.0, 2.0, 3.0])
    assert t == pytest.approx(round(2 * math.sqrt(3), 4))
    assert p == pytest.approx(round(2 * stats.t.sf(2 * math.sqrt(3), df=2), 4))


def test_bmp_is_sign_symmetric_in_t_and_equal_in_p():
    t1, p1 = bmp_test([0.5, 1.5, 1.0, 2.0])
    t2, p2 = bmp_test([-0.5, -1.5, -1.0, -2.0])
    assert t1 == pytest.approx(-t2)
    assert p1 == pytest.approx(p2)


def test_bmp_needs_two_observations():
    for x in ([], [1.0]):
        t, p = bmp_test(x)
        assert np.isnan(t) and np.isnan(p)


def test_bmp_zero_mean_gives_p_one():
    t, p = bmp_test([-1.0, 1.0, -2.0, 2.0])
    assert t == 0.0 and p == 1.0


def path(est, evt):
    """Abnormal returns on days -len(est)-19 ... -20, then on days 0, 1, ..."""
    days = list(range(-19 - len(est), -19)) + list(range(len(evt)))
    return pd.Series(list(est) + list(evt), index=days)


def test_corrado_matches_hand_calculation():
    # ranks 1, 2, 3 of 3 -> U = (-1/4, 0, 1/4) in both events, so
    # k = sqrt(2) * U, S^2 = (1/8 + 0 + 1/8) / 3 and z = (sqrt(2)/4) / S = sqrt(3/2)
    z, p = corrado_test([path([0.1, 0.2], [0.3]), path([-0.5, 0.0], [0.4])], (0, 0))
    assert z == pytest.approx(math.sqrt(1.5), abs=1e-4)
    assert p == pytest.approx(2 * stats.norm.sf(math.sqrt(1.5)), abs=1e-4)


def test_corrado_changes_sign_with_the_returns():
    rng = np.random.default_rng(1)
    paths = [path(rng.normal(size=60), rng.normal(size=3)) for _ in range(5)]
    z, p = corrado_test(paths, (0, 2))
    z_neg, p_neg = corrado_test([-x for x in paths], (0, 2))
    assert z == pytest.approx(-z_neg) and p == pytest.approx(p_neg)


def test_corrado_statistic_is_standard_normal_under_the_null():
    # the check the first version failed: its z had a standard deviation of 1/N
    rng = np.random.default_rng(0)
    z = [corrado_test([path(rng.standard_t(3, size=100), rng.standard_t(3, size=11))
                       for _ in range(10)], (0, 10))[0] for _ in range(400)]
    assert np.mean(z) == pytest.approx(0, abs=0.15)
    assert np.std(z) == pytest.approx(1, abs=0.1)
    assert np.mean(np.abs(z) > 1.96) < 0.08


def test_corrado_finds_a_shift_and_grows_with_the_number_of_events():
    rng = np.random.default_rng(2)
    paths = [path(rng.normal(size=100), rng.normal(1.0, 1.0, size=3)) for _ in range(40)]
    few, _ = corrado_test(paths[:10], (0, 2))
    many, p = corrado_test(paths, (0, 2))
    assert many > few > 0 and p < 0.01


def test_corrado_skips_empty_and_none_events():
    a, b = path([0.1, 0.2], [0.3]), path([-0.5, 0.0], [0.4])
    empty = pd.Series(dtype=float)
    assert corrado_test([None, a, empty, b], (0, 0)) == corrado_test([a, b], (0, 0))


def test_corrado_undefined_cases():
    a = path([0.1, 0.2], [0.3])
    flat = path([0.0, 0.0], [0.0])
    for paths, window in (([], (0, 0)), ([a], (0, 0)), ([None, a], (0, 0)),
                          ([flat, flat], (0, 0)), ([a, a], (5, 6))):
        z, p = corrado_test(paths, window)
        assert np.isnan(z) and np.isnan(p)


@pytest.mark.parametrize(
    "p, expected",
    [(0.0099, "***"), (0.01, "**"), (0.0499, "**"), (0.05, "*"),
     (0.0999, "*"), (0.10, ""), (0.9, ""), (float("nan"), "")],
)
def test_stars_thresholds(p, expected):
    assert stars(p) == expected
