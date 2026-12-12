"""Tests for src/did_model.py on synthetic volume panels."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from did_model import event_panel, fit_event, fit_pooled, is_identified  # noqa: E402

EVENT = pd.Timestamp("2020-06-01")
EFFECT = -0.8


def make_panel(privacy_start="2019-01-01", seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i, (asset, privacy) in enumerate(
            [("XMR", 1), ("ZEC", 1), ("DASH", 1), ("BTC", 0), ("ETH", 0)]):
        start = privacy_start if privacy else "2019-01-01"
        days = pd.date_range(start, "2021-12-31", freq="D")
        common = 0.001 * (days - pd.Timestamp("2019-01-01")).days.to_numpy()
        log_volume = (10 + i + common + EFFECT * privacy * (days > EVENT)
                      + rng.normal(0, 0.1, len(days)))
        frames.append(pd.DataFrame({"date": days, "asset": asset, "privacy": privacy,
                                    "volume": np.exp(log_volume)}))
    return pd.concat(frames, ignore_index=True)


def test_event_fit_recovers_effect_with_finite_clustered_errors():
    r = fit_event(event_panel(make_panel(), EVENT, 60))
    assert r["beta_did"] == pytest.approx(EFFECT, abs=0.1)
    assert 0 < r["se_did"] < 0.2
    assert r["n_clusters"] == 5
    # t(4) has fatter tails than the normal
    assert r["p_value"] < r["p_value_t"] < 0.05


def test_window_and_post_indicator():
    sub = event_panel(make_panel(), EVENT, 10)
    assert sub["date"].min() == EVENT - pd.Timedelta(days=10)
    assert sub["date"].max() == EVENT + pd.Timedelta(days=10)
    assert sub.loc[sub["date"] == EVENT, "post"].eq(0).all()


def test_event_without_treated_pre_period_is_not_identified():
    late = make_panel(privacy_start="2020-07-01")
    assert not is_identified(event_panel(late, EVENT, 60))
    assert is_identified(event_panel(make_panel(), EVENT, 60))


def test_pooled_fit_recovers_effect():
    panel = make_panel()
    r = fit_pooled([event_panel(panel, EVENT, 60)])
    assert r["beta_did"] == pytest.approx(EFFECT, abs=0.1)
    assert np.isfinite(r["se_did"]) and r["se_did"] > 0


def test_fits_report_wild_cluster_bootstrap_p_values():
    r = fit_event(event_panel(make_panel(), EVENT, 60))
    assert 0 <= r["p_value_wild"] < 0.1
    assert r["p_value_wild_rademacher"] >= 2 / 32


def test_randomisation_inference_ranks_the_true_assignment_first():
    r = fit_event(event_panel(make_panel(), EVENT, 60))
    assert r["n_assignments"] == 10
    assert r["p_value_ri"] == r["p_value_ri_beta"] == pytest.approx(0.1)
