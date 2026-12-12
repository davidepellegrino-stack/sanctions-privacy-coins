"""
Difference-in-differences on log volume: sample construction and estimation.
Standard errors are clustered by asset; with only 5 clusters, wild cluster
bootstrap and randomisation inference p-values are computed as well.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from randomization_inference import randomization_pvalue
from wild_bootstrap import wild_cluster_pvalue

# Terms already spanned by the fixed effects are left out: `privacy` by the asset
# effects, `post` by the date effects. Keeping them makes the design matrix
# rank-deficient and the clustered standard errors meaningless.
EVENT_FORMULA = 'log_volume ~ did + C(asset) + C(date)'
# Event effects do not span `post`, so the pooled model keeps it.
POOLED_FORMULA = 'log_volume ~ did + post + C(asset) + C(event_id)'


def event_panel(panel, event_date, window_days):
    """Asset-day observations within +/- window_days of one event."""
    start = event_date - pd.Timedelta(days=window_days)
    end = event_date + pd.Timedelta(days=window_days)
    sub = panel[(panel['date'] >= start) & (panel['date'] <= end)].copy()
    sub['post'] = (sub['date'] > event_date).astype(int)
    sub['did'] = sub['privacy'] * sub['post']
    sub['log_volume'] = np.log(sub['volume'].clip(lower=1))
    sub['event_id'] = event_date.strftime('%Y-%m-%d')
    return sub


def is_identified(sub):
    """True if both treated and control assets are observed before and after."""
    periods = sub.groupby('privacy')['post'].nunique()
    return len(periods) == 2 and bool((periods == 2).all())


def _ols(formula, data):
    return smf.ols(formula, data=data).fit(
        cov_type='cluster', cov_kwds={'groups': data['asset']})


def _randomization(formula, data):
    """Refit under every assignment of treatment to assets; rank |t| and |beta|."""
    fits = {}

    def fit(treated):
        key = frozenset(treated)
        if key not in fits:
            did = data['asset'].isin(treated).astype(int) * data['post']
            fits[key] = _ols(formula, data.assign(did=did))
        return fits[key]

    actual = set(data.loc[data['privacy'] == 1, 'asset'])
    p_t, n = randomization_pvalue(data['asset'], actual,
                                  lambda a: fit(a).tvalues['did'])
    p_beta, _ = randomization_pvalue(data['asset'], actual,
                                     lambda a: fit(a).params['did'])
    return {'p_value_ri': p_t, 'p_value_ri_beta': p_beta, 'n_assignments': n}


def _fit(formula, data):
    model = _ols(formula, data)
    t = float(model.tvalues['did'])
    n_clusters = data['asset'].nunique()
    # Wild cluster bootstrap on the same design matrix statsmodels used.
    column = model.model.exog_names.index('did')
    wild = {w: wild_cluster_pvalue(model.model.endog, model.model.exog, column,
                                   data['asset'].to_numpy(), weights=w)[1]
            for w in ('webb', 'rademacher')}
    return {
        'n_obs': len(data),
        'n_clusters': n_clusters,
        'beta_did': float(model.params['did']),
        'se_did': float(model.bse['did']),
        't_stat': t,
        'p_value': float(model.pvalues['did']),
        # Small-sample reference distribution: t with (clusters - 1) df.
        'p_value_t': float(2 * stats.t.sf(abs(t), n_clusters - 1)),
        'p_value_wild': wild['webb'],
        'p_value_wild_rademacher': wild['rademacher'],
        'r_squared': float(model.rsquared),
        **_randomization(formula, data),
    }


def fit_event(sub):
    return _fit(EVENT_FORMULA, sub)


def fit_pooled(subs):
    return _fit(POOLED_FORMULA, pd.concat(subs, ignore_index=True))
