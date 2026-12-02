"""
Cross-sectional event-study test statistics shared by the analysis scripts:
BMP (Boehmer, Musumeci & Poulsen, 1991), Corrado (1989) rank test and
significance stars. Pure functions, no file or network access.
"""
import numpy as np
import pandas as pd
from scipy import stats


def bmp_test(CARs_std):
    """BMP cross-sectional t-test on standardised CARs.

    Returns (t statistic, two-sided p-value) rounded to 4 decimals, or
    (nan, nan) with fewer than two observations.
    """
    n = len(CARs_std)
    if n < 2:
        return np.nan, np.nan
    t_stat = np.mean(CARs_std) / (np.std(CARs_std, ddof=1) / np.sqrt(n))
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))
    return round(t_stat, 4), round(p_val, 4)


def corrado_test(all_ARs_list):
    """Corrado (1989) non-parametric rank test.

    Each element is one event's abnormal returns with the event-day AR last.
    Empty or None elements are skipped. Returns (z statistic, two-sided
    p-value) rounded to 4 decimals, or (nan, nan) with fewer than two events
    or zero rank variance.
    """
    ranks_list = []
    for ARs in all_ARs_list:
        if ARs is None or len(ARs) == 0:
            continue
        r = stats.rankdata(ARs)
        ranks_list.append(r - (len(r) + 1) / 2)
    if len(ranks_list) < 2:
        return np.nan, np.nan
    event_ranks = np.array([r[-1] for r in ranks_list])
    sigma_K = np.sqrt(np.mean([np.var(r, ddof=1) for r in ranks_list]))
    if sigma_K == 0:
        return np.nan, np.nan
    z_stat = (np.mean(event_ranks) / sigma_K) / np.sqrt(len(event_ranks))
    p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    return round(z_stat, 4), round(p_val, 4)


def stars(p):
    """Significance stars: *** p<0.01, ** p<0.05, * p<0.10."""
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""
