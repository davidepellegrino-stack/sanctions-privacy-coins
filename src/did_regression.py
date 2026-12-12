"""
Difference-in-differences on trading volumes.
log(Volume_i,t) = alpha + beta(Privacy_i x Post_t) + asset FE + date FE + eps
Standard errors clustered at the asset level. With 5 clusters the significance
stars (`sig`) follow the Webb wild cluster bootstrap p-value; `sig_normal`
keeps the stars from the normal reference for comparison.
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import (EVENTS_FILE, DATA_FOLDER, OUTPUT_FOLDER,
                    ASSETS, LABELS, DID_WINDOW_DAYS)
from did_model import event_panel, is_identified, fit_event, fit_pooled
from stats_tests import stars

PRIVACY_LABELS = ['XMR', 'ZEC', 'DASH']

def load_panel(data_folder):
    """Stack the per-asset price files into one asset-day panel."""
    dfs = []
    for asset, label in zip(ASSETS, LABELS):
        df = pd.read_csv(os.path.join(data_folder, f"{asset}.csv"), parse_dates=['date'])
        df['asset'] = label
        df['privacy'] = 1 if label in PRIVACY_LABELS else 0
        dfs.append(df)
    panel = pd.concat(dfs, ignore_index=True)
    return panel.sort_values(['asset', 'date']).reset_index(drop=True)


def load_escalations(events_file):
    """Dates of the escalation events kept in the sample."""
    events = pd.read_excel(events_file, sheet_name="Events Table")
    keep = events['Keep in\nSample?'].astype(str)
    mask = (keep.str.contains('KEEP') & ~keep.str.contains('EXCLUDE')
            & ~keep.str.contains('CAUTION'))
    events = events[mask & (events['Direction'] == 'Escalation')]
    return pd.to_datetime(events['Date']).tolist()


def run_did(panel, event_dates, window_days=DID_WINDOW_DAYS):
    """Event-level table, pooled estimate and the dates that cannot be estimated."""
    rows, identified, skipped = [], [], []
    for event_date in event_dates:
        sub = event_panel(panel, event_date, window_days)
        if len(sub) < 100 or not is_identified(sub):
            skipped.append(str(event_date.date()))
            continue
        identified.append(sub)
        r = fit_event(sub)
        rows.append({
            'event_date': event_date.date(),
            'n_obs': r['n_obs'],
            'beta_did': round(r['beta_did'], 4),
            'se_did':   round(r['se_did'], 4),
            't_stat':   round(r['t_stat'], 4),
            'p_value':  round(r['p_value'], 6),
            'p_value_t': round(r['p_value_t'], 4),
            'p_value_wild': round(r['p_value_wild'], 4),
            'p_value_wild_rademacher': round(r['p_value_wild_rademacher'], 4),
            'p_value_ri': round(r['p_value_ri'], 4),
            'p_value_ri_beta': round(r['p_value_ri_beta'], 4),
            'sig': stars(r['p_value_wild']),
            'sig_normal': stars(r['p_value'])
        })
    pooled = fit_pooled(identified) if identified else None
    return pd.DataFrame(rows), pooled, skipped


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER):
    print("Loading price data...")
    panel = load_panel(data_folder)
    print(f"Panel loaded: {len(panel)} asset-day observations\n")
    esc_events = load_escalations(events_file)
    print(f"Escalation events: {len(esc_events)}\n")

    print("Running DiD regressions for each event...")
    print("=" * 70)
    res_df, pooled, skipped = run_did(panel, esc_events)
    print(f"\nCompleted {len(res_df)} event-level DiD regressions")
    print(f"Skipped (no pre- and post-event data for both groups): {', '.join(skipped) or 'none'}\n")
    if pooled is None:
        print("No event can be estimated.")
        return res_df, pooled
    print(res_df[['event_date','beta_did','se_did','t_stat','p_value','p_value_t',
                  'p_value_wild','p_value_wild_rademacher','p_value_ri',
                  'p_value_ri_beta','sig','sig_normal']].to_string(index=False))

    print("\n" + "=" * 70)
    print("POOLED DiD — All identified escalation events combined")
    print("=" * 70)
    print(f"Pooled panel: {pooled['n_obs']:,} observations, {len(res_df)} events")
    print(f"\nPooled beta:    {pooled['beta_did']:.4f}")
    print(f"SE:             {pooled['se_did']:.4f}")
    print(f"t-stat:         {pooled['t_stat']:.4f}")
    print(f"p-value:        {pooled['p_value']:.4f} (normal), {pooled['p_value_t']:.4f} (t, clusters - 1 df)")
    print(f"Wild bootstrap: {pooled['p_value_wild']:.4f} (Webb), "
          f"{pooled['p_value_wild_rademacher']:.4f} (Rademacher)")
    print(f"Randomisation:  {pooled['p_value_ri']:.4f} (t), {pooled['p_value_ri_beta']:.4f} (beta), "
          f"{pooled['n_assignments']} assignments")
    print(f"Stars (Webb):   {stars(pooled['p_value_wild']) or 'none'}")
    print(f"R-squared:      {pooled['r_squared']:.4f}")

    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, "did_results.csv")
    res_df.to_csv(path, index=False)
    print(f"\nSaved to: {path}")
    return res_df, pooled


if __name__ == "__main__":
    main()
