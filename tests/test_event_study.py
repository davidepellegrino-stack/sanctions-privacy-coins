"""Tests of src/event_study.py on synthetic returns (no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, LABELS, EVENTS_FILE  # noqa: E402
from event_study import load_events, main, run_event_study  # noqa: E402

EVENT = pd.Timestamp("2020-06-01")
JUMP = 0.05  # abnormal return planted on the event day


def make_returns(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-06-01", "2021-01-31", freq="D")
    btc = pd.Series(rng.normal(0, 0.03, len(days)), index=days)
    xmr = 0.001 + 1.5 * btc + rng.normal(0, 0.005, len(days))
    xmr[EVENT] += JUMP
    return btc, xmr


def test_market_model_recovers_alpha_beta_and_planted_abnormal_return():
    btc, xmr = make_returns()
    res = run_event_study(xmr, btc, EVENT, (0, 0))
    assert res["beta"] == pytest.approx(1.5, abs=0.05)
    assert res["alpha"] == pytest.approx(0.001, abs=0.001)
    assert res["n_est"] == 181 and res["n_evt"] == 1
    assert res["CAR"] == pytest.approx(JUMP, abs=0.02)


def test_car_is_the_sum_of_abnormal_returns_over_the_window():
    btc, xmr = make_returns()
    res = run_event_study(xmr, btc, EVENT, (-5, 5))
    assert res["n_evt"] == 11
    assert res["CAR"] == pytest.approx(res["AR"].sum())


def test_too_short_estimation_window_returns_none():
    btc, xmr = make_returns()
    assert run_event_study(xmr, btc, pd.Timestamp("2019-07-15"), (-1, 1)) is None


def test_load_events_keeps_only_keep_rows(tmp_path):
    path = tmp_path / "events.xlsx"
    pd.DataFrame({
        "Date": ["2020-06-01", "2020-07-01", "2020-08-01", None],
        "Keep in\nSample?": ["KEEP", "EXCLUDE", "CAUTION", "KEEP"],
    }).to_excel(path, sheet_name="Events Table", index=False)
    assert list(load_events(path)["Date"]) == [EVENT]


def test_main_writes_one_row_per_event_asset_window(tmp_path, capsys):
    btc, _ = make_returns()
    rng = np.random.default_rng(3)
    for asset, label in zip(ASSETS, LABELS):
        r = btc if label == "BTC" else 0.5 * btc + rng.normal(0, 0.01, len(btc))
        pd.DataFrame({"date": btc.index, "log_return": r.values}).to_csv(
            tmp_path / f"{asset}.csv", index=False)
    pd.DataFrame({
        "Event ID": ["E1"], "Date": ["2020-06-01"], "Country": ["US"],
        "Direction": ["Escalation"], "Severity\n(1-3)": [2], "Relief\nDummy": [0],
        "Keep in\nSample?": ["KEEP"],
    }).to_excel(tmp_path / "events.xlsx", sheet_name="Events Table", index=False)
    out = main(tmp_path, tmp_path / "events.xlsx", tmp_path / "out")
    assert len(out) == 5 * 3  # five assets x three windows
    assert set(out["window"]) == {"[-1,1]", "[-5,5]", "[-5,30]"}
    saved = pd.read_csv(tmp_path / "out" / "event_study_CARs.csv")
    assert list(saved.columns) == list(out.columns)
    assert saved.loc[saved["asset"] == "BTC", "beta"].eq(1.0).all()
    assert "QUICK SUMMARY" in capsys.readouterr().out


def test_published_events_file_loads_with_the_thesis_sample():
    assert len(load_events(EVENTS_FILE)) > 0
