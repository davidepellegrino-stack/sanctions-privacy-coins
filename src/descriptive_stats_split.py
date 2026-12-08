"""
Table 5.2: Descriptive statistics split at Monero delisting (Feb 2024).
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import ASSETS, LABELS, DATA_FOLDER, OUTPUT_FOLDER, MONERO_DELISTING_DATE
from descriptive_stats import load_asset, moments


def split_table(data_folder=DATA_FOLDER, split=MONERO_DELISTING_DATE):
    """One row per (asset, period); the split date belongs to the post period."""
    results = []
    for coin, label in zip(ASSETS, LABELS):
        df = load_asset(coin, data_folder)
        periods = [('Pre-delisting', df[df['date'] < split]),
                   ('Post-delisting', df[df['date'] >= split])]
        for period, part in periods:
            m = moments(part['log_return'])
            results.append({
                'Asset': label, 'Period': period, 'Obs.': m['n'],
                'Mean (%)': m['mean'], 'Std Dev (%)': m['std'],
                'Min (%)': m['min'], 'Max (%)': m['max'],
                'Skewness': m['skew'], 'Ex. Kurtosis': m['kurt'],
            })
    return pd.DataFrame(results)


def main(data_folder=DATA_FOLDER, output_folder=OUTPUT_FOLDER):
    table = split_table(data_folder)
    print(table.to_string(index=False))
    os.makedirs(output_folder, exist_ok=True)
    table.to_csv(os.path.join(output_folder, 'table_5_2_pre_post.csv'), index=False)
    print('\nSaved.')
    return table


if __name__ == "__main__":
    main()
