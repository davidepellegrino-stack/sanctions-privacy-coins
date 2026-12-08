"""Tests of the descriptive statistics tables on hand-checkable data."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, MONERO_DELISTING_DATE  # noqa: E402
import descriptive_stats  # noqa: E402
import descriptive_stats_split  # noqa: E402


def write_prices(folder):
    split = pd.Timestamp(MONERO_DELISTING_DATE)
    dates = pd.date_range(split - pd.Timedelta(days=3), periods=7, freq="D")
    returns = [-0.01, 0.0, 0.01, 0.02, 0.04, 0.06, None]
    for asset in ASSETS:
        pd.DataFrame({"date": dates, "log_return": returns}).to_csv(
            folder / f"{asset}.csv", index=False)


def test_moments_of_a_symmetric_sample():
    m = descriptive_stats.moments(pd.Series([-0.01, 0.0, 0.01, None]))
    assert (m["n"], m["mean"], m["std"], m["min"], m["max"]) == (3, 0.0, 1.0, -1.0, 1.0)
    assert m["skew"] == 0.0
    assert m["kurt"] == pytest.approx(-1.5)


def test_full_sample_table_is_saved_per_asset(tmp_path):
    write_prices(tmp_path)
    descriptive_stats.main(tmp_path, tmp_path / "out")
    saved = pd.read_csv(tmp_path / "out" / "table_5_1_descriptive_stats.csv")
    assert len(saved) == len(ASSETS)
    assert saved["Observations"].eq(6).all()
    assert saved["Mean return (%)"].eq(2.0).all()


def test_split_date_belongs_to_the_post_delisting_period(tmp_path):
    write_prices(tmp_path)
    table = descriptive_stats_split.main(tmp_path, tmp_path / "out")
    first = table[table["Asset"] == "XMR"].set_index("Period")
    assert first.loc["Pre-delisting", "Obs."] == 3
    assert first.loc["Post-delisting", "Obs."] == 3
    assert first.loc["Post-delisting", "Mean (%)"] == pytest.approx(4.0)
    assert (tmp_path / "out" / "table_5_2_pre_post.csv").exists()
