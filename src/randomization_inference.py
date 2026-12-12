"""
Randomisation inference for a difference-in-differences with few clusters
(MacKinnon & Webb, 2020): re-assign treatment to every possible group of
clusters of the same size and see where the actual assignment ranks.

With 3 treated assets out of 5 there are only C(5,3) = 10 assignments, so the
smallest p-value the data can give is 0.1.
"""
import itertools

import numpy as np


def randomization_pvalue(clusters, treated, statistic):
    """
    Two-sided exact p-value of statistic(treated) among all assignments.

    clusters: all cluster labels; treated: the labels actually treated;
    statistic: function of a set of treated labels returning a t-statistic or
    a coefficient. The actual assignment counts, so p >= 1 / n_assignments.
    Returns (p_value, n_assignments).
    """
    labels = sorted(set(clusters))
    treated = set(treated)
    if not treated <= set(labels) or not 0 < len(treated) < len(labels):
        raise ValueError("treated must be a proper, non-empty subset of clusters")
    observed = abs(statistic(treated))
    draws = np.array([abs(statistic(set(combo)))
                      for combo in itertools.combinations(labels, len(treated))])
    p = np.mean(draws >= observed * (1 - 1e-9))
    return float(p), len(draws)
