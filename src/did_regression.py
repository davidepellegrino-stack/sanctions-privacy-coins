"""
Difference-in-differences on trading volumes.
log(Volume_i,t) = alpha + beta(Privacy_i x Post_t) + asset FE + date FE + eps
Standard errors clustered at the asset level.
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import (EVENTS_FILE, DATA_FOLDER, OUTPUT_FOLDER,
                    ASSETS, LABELS, DID_WINDOW_DAYS)
from did_model import event_panel, is_identified, fit_event, fit_pooled
from stats_tests import stars

# ── LOAD PANEL ────────────────────────────────────────────────────────────
print("Loading price data...")
dfs = []
for asset, label in zip(ASSETS, LABELS):
    df = pd.read_csv(os.path.join(DATA_FOLDER, f"{asset}.csv"), parse_dates=['date'])
    df['asset'] = label
    df['privacy'] = 1 if label in ['XMR', 'ZEC', 'DASH'] else 0
    dfs.append(df)
panel = pd.concat(dfs, ignore_index=True).sort_values(['asset', 'date']).reset_index(drop=True)
print(f"Panel loaded: {len(panel)} asset-day observations\n")

# ── LOAD EVENTS ───────────────────────────────────────────────────────────
events_df = pd.read_excel(EVENTS_FILE, sheet_name="Events Table")
keep_mask = events_df['Keep in\nSample?'].astype(str).str.contains('KEEP', na=False)
exclude_mask = events_df['Keep in\nSample?'].astype(str).str.contains('EXCLUDE', na=False)
caution_mask = events_df['Keep in\nSample?'].astype(str).str.contains('CAUTION', na=False)
keep_mask = keep_mask & ~exclude_mask & ~caution_mask
events_df = events_df[keep_mask].copy()
events_df['Date'] = pd.to_datetime(events_df['Date'])
esc_events = events_df[events_df['Direction'] == 'Escalation']['Date'].tolist()
print(f"Escalation events: {len(esc_events)}\n")

# ── EVENT-LEVEL DiD ──────────────────────────────────────────────────────
print("Running DiD regressions for each event...")
print("=" * 70)
all_results = []
identified = []
skipped = []

for event_date in esc_events:
    sub = event_panel(panel, event_date, DID_WINDOW_DAYS)
    if len(sub) < 100 or not is_identified(sub):
        skipped.append(str(event_date.date()))
        continue
    identified.append(sub)
    r = fit_event(sub)
    all_results.append({
        'event_date': event_date.date(),
        'n_obs': r['n_obs'],
        'beta_did': round(r['beta_did'], 4),
        'se_did':   round(r['se_did'], 4),
        't_stat':   round(r['t_stat'], 4),
        'p_value':  round(r['p_value'], 6),
        'p_value_t': round(r['p_value_t'], 4),
        'sig': stars(r['p_value'])
    })

res_df = pd.DataFrame(all_results)
print(f"\nCompleted {len(res_df)} event-level DiD regressions")
print(f"Skipped (no pre- and post-event data for both groups): {', '.join(skipped) or 'none'}\n")
print(res_df[['event_date','beta_did','se_did','t_stat','p_value','p_value_t','sig']].to_string(index=False))

# ── POOLED DiD ────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("POOLED DiD — All identified escalation events combined")
print("=" * 70)

pooled = fit_pooled(identified)
print(f"Pooled panel: {pooled['n_obs']:,} observations, {len(identified)} events")
print(f"\nPooled beta:    {pooled['beta_did']:.4f}")
print(f"SE:             {pooled['se_did']:.4f}")
print(f"t-stat:         {pooled['t_stat']:.4f}")
print(f"p-value:        {pooled['p_value']:.4f} (normal), {pooled['p_value_t']:.4f} (t, clusters - 1 df)")
print(f"R-squared:      {pooled['r_squared']:.4f}")

res_df.to_csv(os.path.join(OUTPUT_FOLDER, "did_results.csv"), index=False)
print(f"\nSaved to: {OUTPUT_FOLDER}/did_results.csv")
