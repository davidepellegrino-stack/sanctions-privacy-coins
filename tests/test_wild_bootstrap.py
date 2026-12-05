"""Tests for src/wild_bootstrap.py against brute-force refits."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wild_bootstrap import WEIGHTS, wild_cluster_pvalue  # noqa: E402


def make_data(beta, seed=0, G=5, n_per=40):
    """Cluster fixed effects plus one regressor, treated in the first 3 clusters."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(G), n_per)
    post = np.tile(np.arange(n_per) >= n_per // 2, G).astype(float)
    d = post * (groups < 3)
    X = np.column_stack([np.eye(G)[groups], post, d])
    y = groups + 0.3 * post + beta * d + rng.normal(0, 1, len(groups))
    return y, X, G + 1, groups


def cluster_t(y, X, column, groups):
    """CR0 clustered t statistic computed the long way."""
    bread = np.linalg.inv(X.T @ X)
    b = bread @ X.T @ y
    u = y - X @ b
    scores = np.array([X[groups == g].T @ u[groups == g] for g in np.unique(groups)])
    V = bread @ scores.T @ scores @ bread
    return b[column] / np.sqrt(V[column, column])


@pytest.mark.parametrize("weights", ["rademacher", "webb"])
def test_matches_refitting_every_bootstrap_sample(weights):
    y, X, col, groups = make_data(beta=0.4, G=4, n_per=20)
    t_obs, p = wild_cluster_pvalue(y, X, col, groups, weights=weights)
    assert t_obs == pytest.approx(cluster_t(y, X, col, groups))

    Z = np.delete(X, col, axis=1)
    fitted = Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    t_star = [cluster_t(fitted + (y - fitted) * np.array(w)[groups], X, col, groups)
              for w in itertools.product(WEIGHTS[weights], repeat=4)]
    assert p == pytest.approx(np.mean(np.abs(t_star) >= abs(t_obs) * (1 - 1e-9)))


def test_rademacher_grid_is_coarse_with_five_clusters():
    y, X, col, groups = make_data(beta=5.0)
    _, p = wild_cluster_pvalue(y, X, col, groups, weights="rademacher")
    assert p * 32 == pytest.approx(round(p * 32))
    assert p >= 2 / 32          # w = 1 and w = -1 always reach |t_obs|


def test_large_effect_is_more_significant_than_no_effect():
    big = wild_cluster_pvalue(*make_data(beta=5.0))[1]
    null = wild_cluster_pvalue(*make_data(beta=0.0))[1]
    assert big < 0.05 < null


def test_weights_have_mean_zero_and_unit_variance():
    for points in WEIGHTS.values():
        assert points.mean() == pytest.approx(0)
        assert (points ** 2).mean() == pytest.approx(1)
