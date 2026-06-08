# src/create_splits.py
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def safe_label_encode_train_test(train_df, test_df, cols):
    """
    Create simple mapping dictionaries for categorical columns based on train values,
    apply to train and test and fill unseen values in test with a reserved integer.
    Returns transformed dataframes and dict of mappings.
    """
    mappings = {}
    for c in cols:
        train_unique = list(train_df[c].astype(str).unique())
        mapping = {v: i for i, v in enumerate(train_unique)}
        reserved = len(train_unique)  # unseen in test will map to this
        # map train and test
        train_df[c] = train_df[c].astype(str).map(mapping)
        test_df[c] = test_df[c].astype(str).map(mapping).fillna(reserved).astype(int)
        mappings[c] = {"mapping": mapping, "reserved": reserved}
    return train_df, test_df, mappings

def create_splits(processed_csv='data/processed/processed_full.csv',
                  out_dir='data/processed', test_size=0.3, random_state=42,
                  target_col='label'):
    print("Loading processed file:", processed_csv)
    df = pd.read_csv(processed_csv, parse_dates=['timestamp'], infer_datetime_format=True)
    if target_col in df.columns:
        strat = df[target_col]
    else:
        strat = None

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=strat)
    os.makedirs(out_dir, exist_ok=True)
    train_df.to_csv(os.path.join(out_dir, 'train_raw.csv'), index=False)
    test_df.to_csv(os.path.join(out_dir, 'test_raw.csv'), index=False)
    print("Saved train_raw.csv and test_raw.csv")

    # Identify categorical columns to encode (objects/categories)
    cat_cols = list(train_df.select_dtypes(include=['object','category']).columns)
    # remove timestamp and target if accidentally listed
    cat_cols = [c for c in cat_cols if c not in (['timestamp', target_col])]

    print("Categorical columns to encode:", cat_cols)

    # Make copies so we don't overwrite original raw files
    X_train = train_df.copy()
    X_test = test_df.copy()

    # Apply safe label encoding
    X_train, X_test, mappings = safe_label_encode_train_test(X_train, X_test, cat_cols)

    # Drop any non-feature columns (keep timestamp and target temporarily)
    feature_cols = [c for c in X_train.columns if c not in (['timestamp', target_col])]
    # Fit scaler on train features
    scaler = StandardScaler()
    scaler.fit(X_train[feature_cols].values)

    # transform
    X_train_scaled = scaler.transform(X_train[feature_cols].values)
    X_test_scaled = scaler.transform(X_test[feature_cols].values)

    # build processed dfs (scaled numeric values), then reattach timestamp and label
    train_proc = pd.DataFrame(X_train_scaled, columns=feature_cols)
    train_proc[target_col] = train_df[target_col].values
    train_proc['timestamp'] = train_df['timestamp'].values
    test_proc = pd.DataFrame(X_test_scaled, columns=feature_cols)
    test_proc[target_col] = test_df[target_col].values
    test_proc['timestamp'] = test_df['timestamp'].values

    # Save processed files
    train_proc.to_csv(os.path.join(out_dir, 'train_processed.csv'), index=False)
    test_proc.to_csv(os.path.join(out_dir, 'test_processed.csv'), index=False)
    print("Saved train_processed.csv and test_processed.csv")

    # Save scaler and mappings
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(mappings, 'models/label_encoders.pkl')
    print("Saved models/scaler.pkl and models/label_encoders.pkl")

if __name__ == '__main__':
    create_splits()
