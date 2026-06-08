import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

def load_csv(path, nrows=None):
    return pd.read_csv(path, nrows=nrows)

def add_synthetic_timestamps(df, start_time='2020-01-01 00:00:00', freq='S'):
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    n = len(df)
    rng = pd.date_range(start=start_time, periods=n, freq=freq)
    df = df.reset_index(drop=True)
    df['timestamp'] = rng
    return df

def simple_feature_engineering(df):
    df = df.copy()
    if 'sbytes' in df.columns and 'spkts' in df.columns:
        df['bytes_per_pkt'] = df['sbytes'] / (df['spkts'].replace(0, np.nan))
        df['bytes_per_pkt'] = df['bytes_per_pkt'].fillna(0)
    if 'spkts' in df.columns and 'dur' in df.columns:
        df['pkts_per_sec'] = df['spkts'] / (df['dur'].replace(0, np.nan))
        df['pkts_per_sec'] = df['pkts_per_sec'].fillna(0)
    return df

def prepare_and_save_all(input_csv, out_processed_csv='data/processed/processed_full.csv',
                         target_col='label', nrows=None):
    print("Loading dataset...")
    df = load_csv(input_csv, nrows=nrows)
    print("Adding synthetic timestamps if missing...")
    df = add_synthetic_timestamps(df)
    print("Feature engineering...")
    df = simple_feature_engineering(df)

    # Ensure label exists
    if 'label' not in df.columns and 'attack_cat' in df.columns:
        df['label'] = (df['attack_cat'] != 'Normal').astype(int)

    df = df.fillna(0)

    os.makedirs(os.path.dirname(out_processed_csv), exist_ok=True)
    df.to_csv(out_processed_csv, index=False)
    print(f"Saved processed full CSV to {out_processed_csv}")

    return df

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/raw/UNSW_full.csv')
    parser.add_argument('--out', default='data/processed/processed_full.csv')
    parser.add_argument('--nrows', type=int, default=None)
    args = parser.parse_args()

    prepare_and_save_all(args.input, args.out, nrows=args.nrows)
