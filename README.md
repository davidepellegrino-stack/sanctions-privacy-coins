# Sanctions and Privacy Coins

[![tests](https://github.com/davidepellegrino-stack/sanctions-privacy-coins/actions/workflows/tests.yml/badge.svg)](https://github.com/davidepellegrino-stack/sanctions-privacy-coins/actions/workflows/tests.yml)

![Sanctions and privacy coins: returns did not react, volumes fell about 63% after the EU 6th package](assets/cover.jpg)

**Do major economic sanctions announcements generate abnormal returns or abnormal trading volumes in privacy-focused cryptocurrencies?**

M1 thesis in Financial Economics, Université Paris 1 Panthéon-Sorbonne. Supervised by Prof. Olena Havrylchyk.

## Research Design

Privacy coins (Monero, Zcash, Dash) offer protocol-level transaction anonymity. This study tests whether 37 sanctions announcements (2014-2026) produce measurable price or volume reactions in these assets, using Bitcoin and Ethereum as transparent-blockchain controls.

### Event Study
- Market model: `R_i,t = α + β R_BTC,t + ε`
- Estimation window: [-200, -20] trading days
- Event windows: [-1,+1], [-5,+5], [-5,+30]
- Inference: BMP test (Boehmer, Musumeci & Poulsen, 1991) and Corrado rank test (1989)

### Difference-in-Differences on Volumes
- `log(Volume_i,t) = α + β(Privacy × Post) + asset FE + date FE + ε`
- Window: ±180 calendar days per event
- Standard errors clustered at the asset level

### Robustness
- Ethereum placebo test
- Pre/post Monero delisting sample split (Feb 2024)
- Severity-3 subsample (14 largest events)

## Key Findings

1. **No significant abnormal returns.** Largest estimate: XMR at -4.01% over [-5,+30], BMP t = -1.55, p = 0.134.
2. **Privacy coin volumes fall after major sanctions.** DiD: EU 6th package β = -1.00 (p < 0.001); NK UNSC failure β = -1.03 (p < 0.001).
3. **Substitution hypothesis.** Evasion demand flows to stablecoins (~84% of illicit crypto by 2025), not privacy coins.

## Reproduction Status

Checked on 3 December 2026 with freshly downloaded Yahoo Finance data. The DiD coefficients above are reproduced (-1.00 and -1.03), but `did_regression.py` does not yet return valid clustered standard errors for them (rank-deficient design matrix). The XMR [-5,+30] estimate is not reproduced either: the scripts give a mean CAR of -2.14% (BMP t = -0.95, p = 0.35, N = 25). Both gaps are open items.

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
│   ├── did_regression.py       # DiD on volumes (event-level + pooled)
│   └── robustness.py           # Placebo, sample split, severity checks
├── tests/                      # Tests for the test statistics and the data loader
├── outputs/                    # Generated tables (CSV)
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt

# 1. Fetch price data
python src/fetch_data.py

# 2. Descriptive statistics
python src/descriptive_stats.py
python src/descriptive_stats_split.py

# 3. Event study
python src/event_study.py
python src/bmp_corrado_tests.py

# 4. Difference-in-differences
python src/did_regression.py

# 5. Robustness checks
python src/robustness.py

# 6. Unit tests (no data or network needed)
pip install pytest && pytest -q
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
