"""Tests of src/caar.py on synthetic returns (no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from caar import caar_bands, group_ar_paths, plot_caar  # noqa: E402

EVENTS = pd.to_datetime(["2020-03-01", "2020-06-01", "2020-09-01", "2020-12-01"])
JUMP = 0.04  # planted abnormal return on the event day, treatment assets only


def make_returns(seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-06-01", "2021-03-31", freq="D")
    btc = pd.Series(rng.normal(0, 0.03, len(days)), index=days)
    cols = {"BTC": btc, "ETH": 0.8 * btc + rng.normal(0, 0.004, len(days))}
    for label in ("XMR", "ZEC", "DASH"):
        r = 1.2 * btc + rng.normal(0, 0.004, len(days))
        for d in EVENTS:
            r[d] += JUMP
        cols[label] = r
    return pd.DataFrame(cols)


def test_planted_jump_shows_up_on_day_zero_for_treatment_only():
    returns = make_returns()
    events = pd.DataFrame({"Date": EVENTS})
    treat = group_ar_paths(returns, events, ["XMR", "ZEC", "DASH"], (-5, 10))
    ctrl = group_ar_paths(returns, events, ["ETH"], (-5, 10))
    assert treat.shape == (4, 16) and list(treat.columns) == list(range(-5, 11))
    assert treat[0].mean() == pytest.approx(JUMP, abs=0.01)
    assert abs(ctrl[0].mean()) < 0.01


def test_caar_is_cumulated_mean_in_percent_and_band_contains_it():
    returns = make_returns()
    paths = group_ar_paths(returns, pd.DataFrame({"Date": EVENTS}),
                           ["XMR", "ZEC", "DASH"], (-5, 10))
    b = caar_bands(paths)
    assert b["caar"].iloc[-1] == pytest.approx(paths.sum(axis=1).mean() * 100)
    assert ((b["lower"] <= b["caar"]) & (b["caar"] <= b["upper"])).all()
    assert (b["n_events"] == 4).all()


def test_band_width_is_the_t_quantile_times_the_standard_error():
    paths = pd.DataFrame([[0.01, 0.02], [0.03, -0.01], [0.02, 0.00]],
                         columns=[0, 1])
    b = caar_bands(paths)
    cum = paths.cumsum(axis=1) * 100
    t = 4.302652729911275  # t(0.975, 2 df)
    se = cum[1].std(ddof=1) / np.sqrt(3)
    assert b.loc[1, "upper"] - b.loc[1, "caar"] == pytest.approx(t * se)


def test_incomplete_event_windows_are_dropped_and_one_event_is_rejected():
    returns = make_returns()
    returns.loc["2020-05-30":"2020-06-03", ["XMR", "ZEC", "DASH"]] = np.nan
    events = pd.DataFrame({"Date": EVENTS})
    paths = group_ar_paths(returns, events, ["XMR", "ZEC", "DASH"], (-5, 10))
    assert pd.Timestamp("2020-06-01") not in paths.index and len(paths) == 3
    with pytest.raises(ValueError):
        caar_bands(paths.iloc[:1])


def test_plot_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    returns = make_returns()
    events = pd.DataFrame({"Date": EVENTS})
    bands = {"Treatment": caar_bands(group_ar_paths(returns, events, ["XMR", "ZEC"], (-5, 10))),
             "Control": caar_bands(group_ar_paths(returns, events, ["ETH"], (-5, 10)))}
    out = plot_caar(bands, str(tmp_path / "f" / "caar.png"), window=(-5, 10))
    assert os.path.getsize(out) > 5000
