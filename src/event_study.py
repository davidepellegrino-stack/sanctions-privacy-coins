"""
Event study: market model estimation and CAR computation.
Computes CARs for all (asset, event, window) combinations.
"""
import pandas as pd
import numpy as np
from scipy import stats
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import (EVENTS_FILE, DATA_FOLDER, OUTPUT_FOLDER,
                    ESTIMATION_WINDOW, EVENT_WINDOWS, MIN_EST_OBS,
                    ASSETS, LABELS, BENCHMARK, TREATMENT, CONTROL)

# ── LOADING ──────────────────────────────────────────────────────────────
def load_returns(data_folder=DATA_FOLDER):
    """Daily log returns of the five assets, one column per label."""
    prices = {}
    for asset, label in zip(ASSETS, LABELS):
        df = pd.read_csv(os.path.join(data_folder, f"{asset}.csv"), parse_dates=['date'])
        df = df.set_index('date').sort_index()
        prices[label] = df['log_return']
    return pd.DataFrame(prices)


def load_events(events_file=EVENTS_FILE):
    """Events flagged KEEP in the sample (CAUTION and EXCLUDE rows are dropped)."""
    events_df = pd.read_excel(events_file, sheet_name="Events Table")
    flag = events_df['Keep in\nSample?'].astype(str)
    keep = flag.str.contains('KEEP', na=False) \
        & ~flag.str.contains('EXCLUDE', na=False) \
        & ~flag.str.contains('CAUTION', na=False)
    events_df = events_df[keep].copy()
    events_df['Date'] = pd.to_datetime(events_df['Date'])
    return events_df.dropna(subset=['Date'])


# ── EVENT STUDY FUNCTION ──────────────────────────────────────────────────
def run_event_study(asset_returns, benchmark_returns, event_date, window):
    """
    Market model event study for a single (asset, event, window).
    R_i,t = alpha + beta * R_BTC,t + epsilon_t
    Returns dict with CAR, AR series, model params, or None.
    """
    est_start = event_date + pd.Timedelta(days=ESTIMATION_WINDOW[0])
    est_end   = event_date + pd.Timedelta(days=ESTIMATION_WINDOW[1])
    evt_start = event_date + pd.Timedelta(days=window[0])
    evt_end   = event_date + pd.Timedelta(days=window[1])

    # Estimation window
    est_mask = (asset_returns.index >= est_start) & (asset_returns.index <= est_end)
    est_asset = asset_returns[est_mask].dropna()
    est_bench = benchmark_returns[est_mask].dropna()
    common_est = est_asset.index.intersection(est_bench.index)
    if len(common_est) < MIN_EST_OBS:
        return None

    # OLS market model
    X = np.column_stack([np.ones(len(common_est)), est_bench[common_est].values])
    y = est_asset[common_est].values
    beta_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = beta_hat[0], beta_hat[1]

    y_hat = alpha + beta * est_bench[common_est].values
    residuals = y - y_hat
    sigma = np.std(residuals, ddof=2)

    # Event window
    evt_mask = (asset_returns.index >= evt_start) & (asset_returns.index <= evt_end)
    evt_asset = asset_returns[evt_mask].dropna()
    evt_bench = benchmark_returns[evt_mask].dropna()
    common_evt = evt_asset.index.intersection(evt_bench.index)
    if len(common_evt) == 0:
        return None

    expected = alpha + beta * evt_bench[common_evt].values
    AR = evt_asset[common_evt].values - expected
    CAR = np.sum(AR)

    return {
        'CAR': CAR, 'AR': AR, 'dates': common_evt,
        'AR_est': residuals, 'est_dates': common_est,
        'alpha': alpha, 'beta': beta, 'sigma': sigma,
        'n_est': len(common_est), 'n_evt': len(common_evt),
    }

# ── CAR TABLE ────────────────────────────────────────────────────────────
def compute_cars(returns, events_df):
    """CAR (in %) for every (event, asset, window) with enough data."""
    results = []
    benchmark_series = returns['BTC']
    for _, event in events_df.iterrows():
        event_date = event['Date']
        for asset in TREATMENT + CONTROL:
            for window in EVENT_WINDOWS:
                res = run_event_study(returns[asset], benchmark_series, event_date, window)
                if res is None:
                    continue
                results.append({
                    'event_id': event['Event ID'], 'event_date': event_date.date(),
                    'country': event['Country'], 'direction': event['Direction'],
                    'severity': event['Severity\n(1-3)'], 'relief': event['Relief\nDummy'],
                    'asset': asset,
                    'group': 'Treatment' if asset in TREATMENT else 'Control',
                    'window': f"[{window[0]},{window[1]}]",
                    'CAR': round(res['CAR'] * 100, 4),
                    'alpha': round(res['alpha'], 6), 'beta': round(res['beta'], 4),
                    'sigma': round(res['sigma'], 6),
                    'n_est': res['n_est'], 'n_evt': res['n_evt'],
                })
    return pd.DataFrame(results)


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER):
    print("Loading price data...")
    returns = load_returns(data_folder)
    print(f"Price data loaded: {len(returns)} trading days")
    print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}\n")

    print("Loading events...")
    events_df = load_events(events_file)
    print(f"Events loaded: {len(events_df)} events after filtering\n")

    print("Running event study...")
    results_df = compute_cars(returns, events_df)
    os.makedirs(output_folder, exist_ok=True)
    results_df.to_csv(os.path.join(output_folder, "event_study_CARs.csv"), index=False)
    print(f"Done. {len(results_df)} combinations computed.")

    print("\n=== QUICK SUMMARY: Mean CAR by Asset and Window ===")
    summary = results_df[results_df['direction'] == 'Escalation'].groupby(
        ['asset', 'window'])['CAR'].agg(['mean', 'count']).round(4)
    print(summary)
    print("\nRun bmp_corrado_tests.py for significance tests.")
    return results_df


if __name__ == "__main__":
    main()
