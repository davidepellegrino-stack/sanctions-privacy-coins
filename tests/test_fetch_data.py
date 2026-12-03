"""Tests for src/fetch_data.py with a fake download (no network, no yfinance)."""
import math
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, SAMPLE_END, TICKERS  # noqa: E402
from fetch_data import build_frame, fetch_all  # noqa: E402


def fake_yahoo(start, end):
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame(
        {"Close": [100.0 + i for i in range(len(days))], "Volume": 1000.0},
        index=days,
    )


def test_first_return_uses_previous_close_and_sample_is_trimmed():
    df = build_frame(fake_yahoo("2020-01-01", "2020-01-10"), "2020-01-03", "2020-01-06")
    assert list(df.columns) == ["date", "price", "volume", "log_return"]
    assert df["date"].iloc[0] == pd.Timestamp("2020-01-03")
    assert df["date"].iloc[-1] == pd.Timestamp("2020-01-06")
    assert df["log_return"].iloc[0] == pytest.approx(math.log(102 / 101))


@pytest.mark.parametrize("raw", [
    pd.DataFrame(),
    fake_yahoo("2020-01-01", "2020-01-05"),                                  # ends early
    fake_yahoo("2020-01-01", "2020-01-10").drop(pd.Timestamp("2020-01-05")),  # gap
    fake_yahoo("2020-01-03", "2020-01-10"),                                  # no previous close
])
def test_incomplete_download_is_rejected(raw):
    with pytest.raises(ValueError):
        build_frame(raw, "2020-01-03", "2020-01-08")


def test_fetch_all_writes_one_csv_per_asset(tmp_path):
    requested = []

    def download(ticker, start, end):
        requested.append(ticker)
        return fake_yahoo(pd.Timestamp(start) - pd.Timedelta(days=7), end)

    fetch_all(download=download, folder=str(tmp_path))
    assert requested == [TICKERS[a] for a in ASSETS]
    for asset in ASSETS:
        df = pd.read_csv(tmp_path / f"{asset}.csv", parse_dates=["date"])
        assert df["date"].iloc[-1] == pd.Timestamp(SAMPLE_END)
        assert not df["log_return"].isna().any()


def test_fetch_all_names_the_failing_ticker(tmp_path):
    with pytest.raises(ValueError, match=TICKERS[ASSETS[0]]):
        fetch_all(download=lambda *a: pd.DataFrame(), folder=str(tmp_path))
    assert not list(tmp_path.iterdir())
