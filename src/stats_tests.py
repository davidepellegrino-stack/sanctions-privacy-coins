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


def corrado_test(ar_paths, window):
    """Corrado rank test on the mean abnormal return over an event window.

    Each element is one event's abnormal returns as a Series indexed by day
    relative to the event, covering the estimation window and the event window.
    Every return is ranked within its own event over both windows together and
    scaled to U = rank / (T + 1) - 1/2 (Corrado & Zivney, 1992, which allows T
    to differ across events). With k_t = sum_i U_it / sqrt(N_t) and S the root
    mean square of k_t over all days,

        z = sum of k_t over the event window / (S * sqrt(days in the window))

    which is Corrado (1989) for one day and Cowan (1992) for longer windows.
    Empty or None elements are skipped. Returns (z statistic, two-sided
    p-value) rounded to 4 decimals, or (nan, nan) with fewer than two events,
    no day in the window or zero rank variance.
    """
    paths = [p for p in ar_paths if p is not None and len(p)]
    if len(paths) < 2:
        return np.nan, np.nan
    scaled = pd.concat(
        [pd.Series(stats.rankdata(p) / (len(p) + 1) - 0.5, index=p.index) for p in paths],
        axis=1)
    k = scaled.sum(axis=1) / np.sqrt(scaled.count(axis=1))
    s = np.sqrt(np.mean(k ** 2))
    in_window = k[(k.index >= window[0]) & (k.index <= window[1])]
    if len(in_window) == 0 or np.isclose(s, 0):
        return np.nan, np.nan
    z_stat = in_window.sum() / (s * np.sqrt(len(in_window)))
    p_val = 2 * stats.norm.sf(abs(z_stat))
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
