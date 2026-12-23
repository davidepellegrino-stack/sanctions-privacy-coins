"""
BMP (Boehmer, Musumeci & Poulsen, 1991) and Corrado (1989) rank tests
on escalation events, for every asset and event window.
"""
import pandas as pd
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import (EVENTS_FILE, DATA_FOLDER, OUTPUT_FOLDER,
                    EVENT_WINDOWS, TREATMENT, CONTROL)
from event_study import load_events, load_returns, run_event_study
from stats_tests import bmp_test, corrado_test, stars


def abnormal_path(res, event_date):
    """Abnormal returns of both windows, indexed by day relative to the event."""
    days = (res['est_dates'].append(res['dates']) - event_date).days
    return pd.Series(np.concatenate([res['AR_est'], res['AR']]), index=days)


def cross_section(returns, events, asset, window):
    """BMP and Corrado statistics for one (asset, window) across events.

    Abnormal returns come from the same market model as event_study.py.
    Events without enough data (or with zero residual variance) are skipped.
    Returns None if fewer than two events remain.
    """
    cars, cars_std, paths = [], [], []
    for _, event in events.iterrows():
        res = run_event_study(returns[asset], returns['BTC'], event['Date'], window)
        if res is None or res['sigma'] == 0:
            continue
        cars.append(res['CAR'] * 100)
        cars_std.append(res['CAR'] / (res['sigma'] * np.sqrt(res['n_evt'])))
        paths.append(abnormal_path(res, event['Date']))

    if len(cars) < 2:
        return None

    bmp_t, bmp_p = bmp_test(np.array(cars_std))
    corrado_z, corrado_p = corrado_test(paths, window)
    return {
        'n': len(cars), 'mean_car': round(np.mean(cars), 4),
        'bmp_t': bmp_t, 'bmp_p': bmp_p,
        'corrado_z': corrado_z, 'corrado_p': corrado_p,
    }


def compute_tests(returns, events_df):
    """One row per (asset, window), escalation events only."""
    escalations = events_df[events_df['Direction'] == 'Escalation']
    rows = []
    for asset in TREATMENT + CONTROL:
        for window in EVENT_WINDOWS:
            s = cross_section(returns, escalations, asset, window)
            if s is None:
                continue
            rows.append({
                'Asset': asset, 'Group': 'Treatment' if asset in TREATMENT else 'Control',
                'Window': f"[{window[0]},{window[1]}]", 'N events': s['n'],
                'Mean CAR (%)': s['mean_car'],
                'BMP t-stat': s['bmp_t'], 'BMP p-value': s['bmp_p'],
                'BMP sig': stars(s['bmp_p']),
                'Corrado z': s['corrado_z'], 'Corrado p': s['corrado_p'],
                'Corrado sig': stars(s['corrado_p']),
            })
    return pd.DataFrame(rows)


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER):
    returns = load_returns(data_folder)
    events_df = load_events(events_file)

    print("Running BMP and Corrado tests...")
    print("=" * 75)
    out_df = compute_tests(returns, events_df)
    for _, r in out_df.iterrows():
        print(f"{r['Asset']:4s} | {r['Window']:10s} | N={r['N events']:2d} | "
              f"Mean CAR={r['Mean CAR (%)']:8.4f}% | "
              f"BMP t={r['BMP t-stat']:6.3f}{r['BMP sig']:3s} (p={r['BMP p-value']:.3f}) | "
              f"Corrado z={r['Corrado z']:6.3f}{r['Corrado sig']:3s} (p={r['Corrado p']:.3f})")
    print("=" * 75)

    os.makedirs(output_folder, exist_ok=True)
    out_df.to_csv(os.path.join(output_folder, "bmp_corrado_results.csv"), index=False)
    print(f"\nSaved to: {output_folder}/bmp_corrado_results.csv")
    print("\n*** = p<0.01  ** = p<0.05  * = p<0.10")
    return out_df


if __name__ == "__main__":
    main()
