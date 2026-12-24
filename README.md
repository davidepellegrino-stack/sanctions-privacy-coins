# Sanctions and Privacy Coins

[![tests](https://github.com/davidepellegrino-stack/sanctions-privacy-coins/actions/workflows/tests.yml/badge.svg)](https://github.com/davidepellegrino-stack/sanctions-privacy-coins/actions/workflows/tests.yml)

![Sanctions and privacy coins: returns did not react, volumes fell about 63% after the EU 6th package](assets/cover.jpg)

**Do major economic sanctions announcements generate abnormal returns or abnormal trading volumes in privacy-focused cryptocurrencies?**

**The main results with charts, in two minutes: [davide-pellegrino.github.io/sanctions-privacy-coins](https://davide-pellegrino.github.io/sanctions-privacy-coins/)**

M1 thesis, Université Paris 1 Panthéon-Sorbonne. Supervised by Prof. Olena Havrylchyk.

## Research Design

Privacy coins (Monero, Zcash, Dash) offer protocol-level transaction anonymity. This study tests whether 37 sanctions announcements (2014-2026) produce measurable price or volume reactions in these assets, using Bitcoin and Ethereum as transparent-blockchain controls.

### Event Study
- Market model: `R_i,t = α + β R_BTC,t + ε`
- Estimation window: [-200, -20] trading days
- Event windows: [-1,+1], [-5,+5], [-5,+30]
- Inference: BMP test (Boehmer, Musumeci & Poulsen, 1991) and Corrado rank test (1989), with ranks over the estimation and event windows together and the multi-day version of Cowan (1992)

### Difference-in-Differences on Volumes
- `log(Volume_i,t) = α + β(Privacy × Post) + asset FE + date FE + ε`
- Window: ±180 calendar days per event; events without pre- and post-event data for both groups are skipped
- Standard errors clustered at the asset level. With only 5 clusters, p-values are also reported against t(4) and from a wild cluster bootstrap-t with the null imposed (Cameron, Gelbach & Miller, 2008), enumerating every weight vector: Webb six-point (7,776) and Rademacher (32)
- Randomisation inference (MacKinnon & Webb, 2020): treatment is re-assigned to every set of 3 of the 5 assets (10 assignments) and the model refitted; the p-value is the share of assignments with |t| (or |β|) at least as large as the actual one, so it cannot be below 0.1

### Robustness
- Ethereum placebo test
- Pre/post Monero delisting sample split (Feb 2024)
- Severity-3 subsample (18 escalation events, 14 of them with price data)

## Key Findings

1. **No significant abnormal returns.** None of the nine estimates (three privacy coins, three windows) differs from zero: the smallest BMP p-value is 0.35. The largest in absolute value is XMR over [-5,+30], with a mean CAR of -2.14% (BMP t = -0.95, N = 25 events). The Corrado rank test agrees: its smallest p-value is also 0.35 (XMR over [-5,+5], z = 0.94).

   | Mean CAR (BMP p-value) | [-1,+1] | [-5,+5] | [-5,+30] |
   |---|---|---|---|
   | XMR | -0.78% (0.36) | +0.11% (0.85) | -2.14% (0.35) |
   | ZEC | +0.16% (0.91) | +0.01% (0.74) | +0.38% (0.96) |
   | DASH | +0.00% (0.57) | +1.43% (0.56) | +1.74% (0.55) |

2. **Privacy coin volumes fall after major sanctions.** DiD: EU 6th package β = -1.00 (SE 0.23); NK UNSC failure β = -1.03 (SE 0.25). Both have p < 0.001 with a normal reference, p ≈ 0.01 with t(4) and p ≈ 0.03 with the Webb wild cluster bootstrap. Pooled over the 25 estimable events: β = -0.29, wild bootstrap p = 0.023. Under randomisation inference the two headline events and the pooled estimate have p = 0.10: the actual assignment is the most extreme of the 10 possible, which is evidence at the 10% level only.
3. **A possible reading, not tested here.** Evasion demand may have gone to stablecoins instead, which made up [84% of illicit crypto volume in 2025](https://www.helpnetsecurity.com/2026/01/12/nation-state-crypto-crime-activity/) according to Chainalysis. This study has no data on who trades, so it cannot confirm it.

## Reproduction Status

Checked on 4 December 2026 with freshly downloaded Yahoo Finance data. The two DiD coefficients above are reproduced with finite clustered standard errors: the earlier specification also included the `privacy` and `post` main effects, which the asset and date fixed effects already absorb. 25 of the 32 escalation events can be estimated; the other 7 (2014 to September 2017) lack pre- and post-event data for both groups. With only 5 clusters, clustered inference is fragile: under Rademacher weights the two headline events and the pooled estimate have p = 0.0625, the smallest value 32 weight vectors allow. With 3 treated and 2 control assets the wild bootstrap is itself only approximate (MacKinnon & Webb, 2018), so read all p-values with caution. Randomisation inference (`p_value_ri`, `p_value_ri_beta`, checked 12 December 2026) does not rely on the bootstrap, but assumes the assets are exchangeable under the null. The significance stars in `did_results.csv` follow the Webb wild bootstrap p-value (`sig`); the stars from the normal reference are kept in `sig_normal`.

The event study was run again on 23 December 2026 with a new download and gives the table above. The written thesis reports a larger XMR estimate for [-5,+30]: -4.01%, BMP t = -1.55, p = 0.134. These scripts do not reproduce that figure, so this README reports the value they give. The conclusion is the same in both: no significant abnormal return. In `bmp_corrado_results.csv` Bitcoin is its own benchmark, so its abnormal returns are zero by construction and its test statistics have no meaning.

**Correction to the Corrado test (23 December 2026).** Until this date `corrado_test` divided the mean rank by the square root of the number of events instead of multiplying, which made every z-statistic N times too small. It also ranked returns inside the event window only and tested the last day of the window. The written thesis uses that version (for example z = 0.020, p = 0.984 for XMR over [-5,+30]), so its Corrado figures should not be used. The corrected test gives z = 0.11, p = 0.91 for the same case, and no estimate in the main table or in the robustness checks is significant at 10%. The conclusion of the thesis does not change. A unit test now checks that the statistic is standard normal when there is no effect.

## Repository Structure

```
├── data/                       # Price CSVs + sanctions events Excel
│   ├── sanctions_events.xlsx   # 42 hand-collected events (see data/README.md)
│   └── sanctions_events.csv    # same table as CSV
├── src/
│   ├── config.py               # All parameters and paths
│   ├── fetch_data.py           # Download from Yahoo Finance (yfinance)
│   ├── descriptive_stats.py    # Table 5.1: full-sample statistics
│   ├── descriptive_stats_split.py  # Table 5.2: pre/post delisting
│   ├── event_study.py          # Market model + CAR computation
│   ├── stats_tests.py          # BMP, Corrado and significance stars (shared)
│   ├── bmp_corrado_tests.py    # BMP and Corrado significance tests
│   ├── caar.py                 # CAAR paths with cross-sectional 95% bands (escalation events)
│   ├── did_model.py            # DiD sample construction and estimation
│   ├── wild_bootstrap.py       # Wild cluster bootstrap-t (few clusters)
│   ├── randomization_inference.py  # Exact p-value over all treatment assignments
│   ├── did_regression.py       # DiD on volumes (event-level + pooled)
│   ├── robustness.py           # Placebo, sample split, severity checks
│   └── run_all.py              # Runs every step above in order (optionally after the download)
├── tests/                      # Tests for the test statistics, data loader, bootstrap, descriptive tables, event study, randomisation inference, significance tests, robustness and DiD pipeline
├── outputs/                    # Generated tables (CSV)
├── requirements.txt
└── README.md
```

### CAAR plot

`src/caar.py` averages the market-model abnormal returns of each group per event and day, cumulates them from day -5 and averages across escalation events; the band is a cross-sectional t interval (mean +/- t(0.975, N-1) x s / sqrt(N)). Only events with a complete [-5, +30] window enter, so N differs by group: 25 events for the privacy coins (returns start in November 2017) and 31 for the controls. On the data of 9 December 2026 the privacy-coin CAAR at day +30 is -0.01% (band -9.96% to +9.94%) and the control CAAR +0.43% (band -2.17% to +3.02%): the bands contain zero throughout. The band treats events as independent, which clustered announcements (EU packages close together) may not satisfy.

## Usage

```bash
pip install -r requirements.txt

# Everything in one command (download, then every table and the CAAR figure):
python src/run_all.py             # add --no-fetch to reuse the CSVs already in data/

# Or step by step:
# 1. Fetch price data
python src/fetch_data.py

# 2. Descriptive statistics
python src/descriptive_stats.py
python src/descriptive_stats_split.py

# 3. Event study
python src/event_study.py
python src/bmp_corrado_tests.py
python src/caar.py   # CAAR plot with 95% bands -> outputs/figures/caar_escalation.png

# 4. Difference-in-differences
python src/did_regression.py

# 5. Robustness checks
python src/robustness.py

# 6. Unit tests (no data or network needed)
pip install -r requirements.txt pytest && pytest -q
```

**Note:** The events dataset ships in `data/` (documented in [data/README.md](data/README.md)); price CSVs are downloaded by `src/fetch_data.py`. The events Excel file uses columns: `Date`, `Event ID`, `Direction`, `Severity (1-3)`, `Country`, `Relief Dummy`, `Keep in Sample?`.

## Data Sources
- **Prices and volumes:** Yahoo Finance daily data via `yfinance`, as in the final thesis. Sample to 31 March 2026; returns start on 18 September 2014 for BTC and 10 November 2017 for XMR, ZEC, DASH and ETH.
- **Sanctions events:** Hand-collected from OFAC SDN List, EU Official Journal, UN Security Council resolutions

## Citation

Pellegrino, D. (2026). *Sanctions and Privacy Coins: Do Major Economic Sanctions Announcements Generate Abnormal Returns and Abnormal Trading Volumes in Privacy-Focused Cryptocurrencies?* M1 Thesis, Université Paris 1 Panthéon-Sorbonne.

## Author

Davide Pellegrino · M2 Financial Economics, Université Paris 1 Panthéon-Sorbonne · [LinkedIn](https://www.linkedin.com/in/pellegrino-davide/)

Other projects: [Portfolio risk analyzer](https://github.com/davidepellegrino-stack/portfolio-risk-analyzer) · [Credit scoring model](https://github.com/davidepellegrino-stack/credit-scoring-model)
