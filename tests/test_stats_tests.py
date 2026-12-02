"""Known-input tests for src/stats_tests.py (no data files needed)."""
import math
import os
import sys

import numpy as np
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


def test_corrado_both_events_rank_highest():
    # centred ranks of 3 returns are (-1, 0, 1); event day ranked top in both
    # events -> mean event rank 1, sigma_K 1, z = 1 / sqrt(2)
    z, p = corrado_test([[0.1, 0.2, 0.3], [-0.5, 0.0, 0.4]])
    assert z == pytest.approx(round(1 / math.sqrt(2), 4))
    assert p == pytest.approx(round(2 * stats.norm.sf(1 / math.sqrt(2)), 4))


def test_corrado_opposite_event_ranks_cancel():
    z, p = corrado_test([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]])
    assert z == 0.0 and p == 1.0


def test_corrado_skips_empty_and_none_events():
    base = corrado_test([[0.1, 0.2, 0.3], [-0.5, 0.0, 0.4]])
    assert corrado_test([None, [0.1, 0.2, 0.3], [], [-0.5, 0.0, 0.4]]) == base


def test_corrado_needs_two_usable_events():
    for x in ([], [[0.1, 0.2]], [None, [0.1, 0.2, 0.3]]):
        z, p = corrado_test(x)
        assert np.isnan(z) and np.isnan(p)


def test_corrado_constant_returns_have_no_rank_variance():
    # all tied -> equal ranks -> zero variance -> undefined statistic
    z, p = corrado_test([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.isnan(z) and np.isnan(p)


@pytest.mark.parametrize(
    "p, expected",
    [(0.0099, "***"), (0.01, "**"), (0.0499, "**"), (0.05, "*"),
     (0.0999, "*"), (0.10, ""), (0.9, ""), (float("nan"), "")],
)
def test_stars_thresholds(p, expected):
    assert stars(p) == expected
