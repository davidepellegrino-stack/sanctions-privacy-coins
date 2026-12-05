"""
Wild cluster bootstrap-t for one OLS coefficient (Cameron, Gelbach & Miller, 2008),
with the null imposed (restricted residuals).

With G clusters there are only (number of weight points)**G weight vectors, so all
of them are enumerated: the p-value is exact for the bootstrap distribution and
does not depend on a random seed.
"""
import itertools

import numpy as np

WEIGHTS = {
    'rademacher': np.array([-1.0, 1.0]),
    # Webb (2023) six-point weights: finer p-value grid when clusters are few.
    'webb': np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                      np.sqrt(0.5), 1.0, np.sqrt(1.5)]),
}


def _residualise(Z, A):
    """Residuals of each column of A on Z (Z may be rank deficient)."""
    coef = np.linalg.lstsq(Z, A, rcond=None)[0]
    return A - Z @ coef


def wild_cluster_pvalue(y, X, column, groups, weights='webb'):
    """
    Two-sided p-value for H0: coefficient of X[:, column] equals zero.

    y: (n,) outcome; X: (n, k) design matrix; groups: (n,) cluster labels.
    Returns (t_stat, p_value). t_stat is CR0 clustered: the usual finite-sample
    factor scales the observed and bootstrap statistics alike, so it cancels.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    labels, idx = np.unique(np.asarray(groups), return_inverse=True)
    n, G = len(y), len(labels)
    D = np.eye(G)[idx]                          # n x G cluster indicators
    Z = np.delete(X, column, axis=1)

    d = _residualise(Z, X[:, column])           # Frisch-Waugh-Lovell
    dd = d @ d
    u_r = _residualise(Z, y)                    # residuals with the null imposed
    A = _residualise(Z, D * u_r[:, None])       # n x G, one column per cluster

    c = d @ A / dd                              # beta*(w) = c . w
    # Cluster scores as a linear map of w: s(w) = S w
    S = D.T @ (d[:, None] * A) - np.outer(D.T @ (d * d), c)

    def t_values(W):
        scores = W @ S.T
        return (W @ c) / (np.sqrt((scores ** 2).sum(axis=1)) / dd)

    W = np.array(list(itertools.product(WEIGHTS[weights], repeat=G)))
    t_obs = t_values(np.ones((1, G)))[0]        # w = 1 reproduces the sample
    t_star = t_values(W)
    p = np.mean(np.abs(t_star) >= abs(t_obs) * (1 - 1e-9))
    return float(t_obs), float(p)
