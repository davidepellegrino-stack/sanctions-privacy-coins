"""Tests of src/robustness.py on synthetic returns (no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, LABELS, MONERO_DELISTING_DATE  # noqa: E402
from robustness import main, subsamples  # noqa: E402

DATES = ["2023-06-01", "2023-09-01", MONERO_DELISTING_DATE, "2024-06-01", "2024-09-01"]


def events_frame():
    return pd.DataFrame({
        "Date": pd.to_datetime(DATES),
        "Direction": ["Escalation"] * 4 + ["De-escalation"],
        "Severity\n(1-3)": [3, 2, 3, 1, 3],
        "Keep in\nSample?": ["KEEP"] * 5,
    })


def test_subsamples_split_escalations_at_the_delisting_date():
    samples = subsamples(events_frame())
    assert [len(samples[k]) for k in
            ("Placebo (ETH)", "Pre-delisting", "Post-delisting", "High severity")] == [4, 2, 2, 2]
    assert pd.Timestamp(MONERO_DELISTING_DATE) in set(samples["Post-delisting"]["Date"])


def test_main_writes_placebo_for_eth_and_checks_for_privacy_coins(tmp_path, capsys):
    rng = np.random.default_rng(0)
    days = pd.date_range("2022-06-01", "2024-12-31", freq="D")
    btc = rng.normal(0, 0.03, len(days))
    for asset, label in zip(ASSETS, LABELS):
        r = btc if label == "BTC" else btc + rng.normal(0, 0.01, len(days))
        pd.DataFrame({"date": days, "log_return": r}).to_csv(
            tmp_path / f"{asset}.csv", index=False)
    events_frame().to_excel(tmp_path / "events.xlsx", sheet_name="Events Table", index=False)

    main(tmp_path, tmp_path / "events.xlsx", tmp_path / "out")

    saved = pd.read_csv(tmp_path / "out" / "robustness_results.csv")
    placebo = saved["Sample"] == "Placebo (ETH)"
    assert set(saved.loc[placebo, "Asset"]) == {"ETH"} and placebo.sum() == 3
    assert set(saved.loc[~placebo, "Asset"]) == {"XMR", "ZEC", "DASH"}
    assert len(saved) == 3 + 3 * 3 * 3  # three checks x three coins x three windows
    assert saved.loc[~placebo, "N"].eq(2).all()
    assert "High severity events: 2" in capsys.readouterr().out
