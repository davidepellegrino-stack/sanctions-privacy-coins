"""
Download daily close and volume data from Yahoo Finance (via yfinance).
Computes log returns and saves one CSV per asset to data/, restricted to the
thesis sample period (see SAMPLE_START and SAMPLE_END in config.py).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import ASSETS, DATA_FOLDER, TICKERS, SAMPLE_START, SAMPLE_END  # noqa: E402


def build_frame(raw, start, end):
    """Turn a Yahoo daily table into date, price, volume, log_return.

    The close before `start` is used for the first return, then dropped, so
    the output begins on `start`. Raises ValueError if the data does not cover
    the sample or has gaps, so that a partial download is never saved.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if raw is None or raw.empty:
        raise ValueError("empty download")
    df = pd.DataFrame({
        'date': pd.to_datetime(raw.index),
        'price': raw['Close'].to_numpy(dtype=float),
        'volume': raw['Volume'].to_numpy(dtype=float),
    }).sort_values('date').reset_index(drop=True)
    df = df[df['date'] <= end]
    df['log_return'] = np.log(df['price'] / df['price'].shift(1))
    df = df[df['date'] >= start].reset_index(drop=True)

    expected = pd.date_range(start, end, freq='D')
    missing = expected.difference(df['date'])
    if len(missing):
        raise ValueError(f"{len(missing)} missing days, first {missing[0].date()}")
    if df[['price', 'volume', 'log_return']].isna().any().any():
        raise ValueError("missing price, volume or return inside the sample")
    return df


def yahoo_download(ticker, start, end):
    """Daily history from `start` to `end`, both included."""
    import yfinance as yf  # imported here so the tests do not need it

    # A week of extra history provides the previous close; Yahoo's end is exclusive.
    return yf.download(
        ticker,
        start=pd.Timestamp(start) - pd.Timedelta(days=7),
        end=pd.Timestamp(end) + pd.Timedelta(days=1),
        interval='1d', auto_adjust=False, progress=False, multi_level_index=False,
    )


def fetch_all(download=yahoo_download, folder=DATA_FOLDER):
    os.makedirs(folder, exist_ok=True)
    for asset in ASSETS:
        ticker, start = TICKERS[asset], SAMPLE_START[asset]
        print(f"Fetching {asset} ({ticker})...")
        try:
            df = build_frame(download(ticker, start, SAMPLE_END), start, SAMPLE_END)
        except ValueError as err:
            raise ValueError(f"{ticker}: {err}") from err
        df.to_csv(os.path.join(folder, f'{asset}.csv'), index=False)
        print(f"  {asset} done: {len(df)} rows, "
              f"{df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")


if __name__ == "__main__":
    fetch_all()
