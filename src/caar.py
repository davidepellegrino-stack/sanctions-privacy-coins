"""
Cumulative average abnormal returns (CAAR) with confidence bands.

For each event, the abnormal returns of the assets in a group (privacy coins or
controls) are averaged day by day from the market model of event_study.py. The
event-level paths are cumulated from the first day of the window and averaged
across events. The band is a cross-sectional t interval, mean +/- t(0.975, N-1)
* s / sqrt(N), where s is the standard deviation of the cumulated paths across
events on that day. Events enter equally, whatever their size.

Run:  python src/caar.py     (needs the price CSVs from fetch_data.py)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from config import (DATA_FOLDER, EVENTS_FILE, OUTPUT_FOLDER, TREATMENT, CONTROL)
from event_study import load_events, load_returns, run_event_study

WINDOW = (-5, 30)
LEVEL = 0.95


def group_ar_paths(returns, events_df, assets, window=WINDOW):
    """
    Events x relative-day matrix of the group's mean abnormal return.

    The mean is over the assets of the group with a market-model fit for that
    event. Events whose window is not complete (a missing day for every asset,
    or no asset estimable) are dropped, so the CAAR is built on the same events
    on every day. Returns a DataFrame indexed by event date, columns = days.
    """
    days = np.arange(window[0], window[1] + 1)
    benchmark = returns['BTC']
    rows, index = [], []
    for event_date in events_df['Date']:
        per_asset = []
        for asset in assets:
            res = run_event_study(returns[asset], benchmark, event_date, window)
            if res is None:
                continue
            rel = (pd.DatetimeIndex(res['dates']) - event_date).days
            per_asset.append(pd.Series(res['AR'], index=rel).reindex(days))
        if not per_asset:
            continue
        mean_ar = pd.concat(per_asset, axis=1).mean(axis=1, skipna=True)
        if mean_ar.isna().any():
            continue
        rows.append(mean_ar.values)
        index.append(event_date)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index), columns=days)


def caar_bands(ar_paths, level=LEVEL):
    """CAAR (in %) with a cross-sectional t band, one row per relative day."""
    n = len(ar_paths)
    if n < 2:
        raise ValueError("need at least two events for a confidence band")
    cum = ar_paths.cumsum(axis=1) * 100
    mean = cum.mean(axis=0)
    se = cum.std(axis=0, ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return pd.DataFrame({'caar': mean, 'se': se, 'lower': mean - half,
                         'upper': mean + half, 'n_events': n})


def plot_caar(bands_by_group, path, window=WINDOW):
    """One line and one shaded band per group; saves a PNG and returns the path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {'Treatment': '#c0392b', 'Control': '#1f4e79'}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, b in bands_by_group.items():
        c = colours.get(name)
        ax.plot(b.index, b['caar'], color=c, lw=1.8,
                label=f"{name} (N = {int(b['n_events'].iloc[0])} events)")
        ax.fill_between(b.index, b['lower'], b['upper'], color=c, alpha=0.15, lw=0)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(0, color='grey', lw=0.8, ls='--')
    ax.set_xlim(*window)
    ax.set_xlabel("Days relative to the sanctions announcement")
    ax.set_ylabel("CAAR from day %d (%%)" % window[0])
    ax.set_title("Escalation events: cumulative average abnormal return, 95% band")
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER):
    returns = load_returns(data_folder)
    events_df = load_events(events_file)
    events_df = events_df[events_df['Direction'] == 'Escalation']
    print(f"Escalation events: {len(events_df)}")

    bands = {}
    for name, assets in (('Treatment', TREATMENT), ('Control', CONTROL)):
        paths = group_ar_paths(returns, events_df, assets)
        bands[name] = caar_bands(paths)
        end = bands[name].iloc[-1]
        print(f"{name}: N = {len(paths)} events, CAAR[{WINDOW[0]},{WINDOW[1]}] = "
              f"{end['caar']:.2f}% (95% band {end['lower']:.2f} to {end['upper']:.2f})")

    os.makedirs(output_folder, exist_ok=True)
    table = pd.concat(bands, names=['group', 'day']).reset_index()
    table.round(4).to_csv(os.path.join(output_folder, "caar_escalation.csv"), index=False)
    fig_path = plot_caar(bands, os.path.join(output_folder, "figures", "caar_escalation.png"))
    print(f"Saved {fig_path}")
    return bands


if __name__ == "__main__":
    main()
