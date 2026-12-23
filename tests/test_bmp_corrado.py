"""Tests of src/bmp_corrado_tests.py on synthetic returns (no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, LABELS  # noqa: E402
from bmp_corrado_tests import cross_section, main  # noqa: E402

EVENTS = pd.to_datetime(["2020-03-01", "2020-06-01", "2020-09-01", "2020-12-01"])
JUMP = 0.08  # abnormal return planted in XMR on every event day


def make_returns(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-06-01", "2021-03-31", freq="D")
    btc = rng.normal(0, 0.03, len(days))
    returns = pd.DataFrame(
        {label: btc + rng.normal(0, 0.005, len(days)) for label in LABELS}, index=days)
    returns["BTC"] = btc
    returns.loc[EVENTS, "XMR"] += JUMP
    return returns


def events_frame():
    return pd.DataFrame({"Date": EVENTS})


def test_planted_jump_is_found_by_bmp():
    s = cross_section(make_returns(), events_frame(), "XMR", (-1, 1))
    assert s["n"] == 4
    assert s["mean_car"] == pytest.approx(JUMP * 100, abs=2.0)
    # earlier jumps sit in later estimation windows and inflate their sigma
    assert s["bmp_t"] > 3 and s["bmp_p"] < 0.05


def test_planted_jump_is_found_by_corrado_on_the_event_day():
    s = cross_section(make_returns(), events_frame(), "XMR", (0, 0))
    assert s["corrado_z"] > 2 and s["corrado_p"] < 0.05


def test_fewer_than_two_usable_events_returns_none():
    assert cross_section(make_returns(), events_frame().iloc[:1], "XMR", (-1, 1)) is None


def test_main_uses_escalations_only_and_writes_the_table(tmp_path, capsys):
    returns = make_returns()
    for asset, label in zip(ASSETS, LABELS):
        pd.DataFrame({"date": returns.index, "log_return": returns[label].values}).to_csv(
            tmp_path / f"{asset}.csv", index=False)
    pd.DataFrame({
        "Date": list(EVENTS) + [pd.Timestamp("2021-02-01")],
        "Direction": ["Escalation"] * 4 + ["De-escalation"],
        "Keep in\nSample?": ["KEEP"] * 5,
    }).to_excel(tmp_path / "events.xlsx", sheet_name="Events Table", index=False)

    main(tmp_path, tmp_path / "events.xlsx", tmp_path / "out")

    saved = pd.read_csv(tmp_path / "out" / "bmp_corrado_results.csv")
    # BTC is its own benchmark (residuals are zero up to rounding), so check the others
    assert (saved.loc[saved["Asset"] != "BTC"].groupby("Asset").size() == 3).all()
    assert saved["N events"].eq(4).all()
    assert "Running BMP and Corrado tests" in capsys.readouterr().out
