"""
Robustness checks:
  1. Ethereum placebo (transparent blockchain, should show no effect)
  2. Pre/post Monero delisting sample split (Feb 2024)
  3. High severity subsample (Severity = 3)
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import (EVENTS_FILE, DATA_FOLDER, OUTPUT_FOLDER,
                    EVENT_WINDOWS, TREATMENT, MONERO_DELISTING_DATE)
from bmp_corrado_tests import cross_section
from event_study import load_events, load_returns
from stats_tests import stars


def run_tests(returns, assets, events, label):
    """BMP and Corrado rows for each (asset, window) on one set of events."""
    rows = []
    for asset in assets:
        for window in EVENT_WINDOWS:
            s = cross_section(returns, events, asset, window)
            if s is None:
                continue
            rows.append({
                'Sample': label, 'Asset': asset, 'Window': f"[{window[0]},{window[1]}]",
                'N': s['n'], 'Mean CAR': s['mean_car'],
                'BMP t': s['bmp_t'], 'BMP p': s['bmp_p'], 'BMP sig': stars(s['bmp_p']),
                'Corrado z': s['corrado_z'], 'Corrado p': s['corrado_p'],
                'Corrado sig': stars(s['corrado_p']),
            })
    return rows


def subsamples(events_df):
    """Event sets of the three checks, all restricted to escalations.

    The split date itself belongs to the post-delisting sample.
    """
    escalations = events_df[events_df['Direction'] == 'Escalation']
    split = pd.Timestamp(MONERO_DELISTING_DATE)
    return {
        'Placebo (ETH)': escalations,
        'Pre-delisting': escalations[escalations['Date'] < split],
        'Post-delisting': escalations[escalations['Date'] >= split],
        'High severity': escalations[escalations['Severity\n(1-3)'].astype(str) == '3'],
    }


def compute_robustness(returns, events_df):
    """All robustness rows: ETH for the placebo, privacy coins otherwise."""
    rows = []
    for label, events in subsamples(events_df).items():
        assets = ['ETH'] if label == 'Placebo (ETH)' else TREATMENT
        rows += run_tests(returns, assets, events, label)
    return pd.DataFrame(rows)


def print_rows(table, label, corrado=False):
    if table.empty:
        return
    for _, r in table[table['Sample'] == label].iterrows():
        line = (f"{r['Asset']:4s} | {r['Window']:10s} | N={r['N']:2d} | "
                f"Mean CAR={r['Mean CAR']:8.4f}% | BMP t={r['BMP t']:6.3f}{r['BMP sig']:3s}")
        if corrado:
            line += f" | Corrado z={r['Corrado z']:6.3f}{r['Corrado sig']:3s}"
        print(line)


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER):
    returns = load_returns(data_folder)
    events_df = load_events(events_file)
    sizes = {label: len(events) for label, events in subsamples(events_df).items()}
    table = compute_robustness(returns, events_df)

    print("=" * 70)
    print("ROBUSTNESS 1: PLACEBO TEST (ETH as fake treatment)")
    print("=" * 70)
    print_rows(table, 'Placebo (ETH)', corrado=True)

    print("\n" + "=" * 70)
    print(f"ROBUSTNESS 2: SAMPLE SPLIT at {MONERO_DELISTING_DATE}")
    print("=" * 70)
    print(f"Pre: {sizes['Pre-delisting']} events | Post: {sizes['Post-delisting']} events\n")
    print_rows(table, 'Pre-delisting')
    print()
    print_rows(table, 'Post-delisting')

    print("\n" + "=" * 70)
    print("ROBUSTNESS 3: HIGH SEVERITY EVENTS ONLY (Severity = 3)")
    print("=" * 70)
    print(f"High severity events: {sizes['High severity']}\n")
    print_rows(table, 'High severity')

    os.makedirs(output_folder, exist_ok=True)
    table.to_csv(os.path.join(output_folder, "robustness_results.csv"), index=False)
    print(f"\nSaved to: {output_folder}/robustness_results.csv")
    return table


if __name__ == "__main__":
    main()
