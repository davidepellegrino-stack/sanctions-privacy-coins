"""
Table 5.1: Descriptive statistics of daily log returns.
"""
import pandas as pd
from scipy import stats
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import ASSETS, LABELS, DATA_FOLDER, OUTPUT_FOLDER


def load_asset(coin, data_folder=DATA_FOLDER):
    return pd.read_csv(os.path.join(data_folder, f'{coin}.csv'), parse_dates=['date'])


def moments(r):
    """Mean, dispersion and range in percent, plus skewness and excess kurtosis.

    The standard deviation uses ddof=1; skewness and kurtosis are the
    uncorrected (biased) moment estimators of scipy.stats.
    """
    r = r.dropna()
    return {
        'n': len(r),
        'mean': round(r.mean() * 100, 4),
        'std': round(r.std() * 100, 4),
        'min': round(r.min() * 100, 4),
        'max': round(r.max() * 100, 4),
        'skew': round(stats.skew(r), 4),
        'kurt': round(stats.kurtosis(r), 4),
    }


def full_sample_table(data_folder=DATA_FOLDER):
    results = []
    for coin, label in zip(ASSETS, LABELS):
        df = load_asset(coin, data_folder)
        m = moments(df['log_return'])
        results.append({
            'Asset': label,
            'Observations': m['n'],
            'Start date': df['date'].min().strftime('%Y-%m-%d'),
            'End date': df['date'].max().strftime('%Y-%m-%d'),
            'Mean return (%)': m['mean'],
            'Std dev (%)': m['std'],
            'Min (%)': m['min'],
            'Max (%)': m['max'],
            'Skewness': m['skew'],
            'Excess kurtosis': m['kurt'],
        })
    return pd.DataFrame(results)


def main(data_folder=DATA_FOLDER, output_folder=OUTPUT_FOLDER):
    table = full_sample_table(data_folder)
    print(table.to_string(index=False))
    os.makedirs(output_folder, exist_ok=True)
    table.to_csv(os.path.join(output_folder, 'table_5_1_descriptive_stats.csv'), index=False)
    print(f'\nSaved to {output_folder}/table_5_1_descriptive_stats.csv')
    return table


if __name__ == "__main__":
    main()
