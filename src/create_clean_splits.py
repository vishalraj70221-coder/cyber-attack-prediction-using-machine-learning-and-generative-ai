# src/create_clean_splits.py
"""
Create clean train/test processed files using original UNSW train/test CSVs.
Fits encoders and scaler on TRAIN only, applies them to TEST.
Saves:
 - data/processed/train_raw.csv
 - data/processed/test_raw.csv
 - data/processed/train_processed.csv
 - data/processed/test_processed.csv
 - data/processed/processed_full.csv  (optional combined)
 - models/scaler.pkl
 - models/label_encoders.pkl
"""
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

TRAIN_RAW = "data/raw/UNSW_train.csv"
TEST_RAW  = "data/raw/UNSW_test.csv"
OUT_DIR = "data/processed"
MODELS_DIR = "models"

def add_synthetic_timestamps_if_missing(df, start_time="2020-01-01 00:00:00", freq="S"):
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    n = len(df)
    rng = pd.date_range(start=start_time, periods=n, freq=freq)
    df = df.reset_index(drop=True)
    df["timestamp"] = rng
    return df

def basic_feature_engineering(df):
    df = df.copy()
    # adjust to your column names in UNSW: sbytes/spkts exist
    if "sbytes" in df.columns and "spkts" in df.columns:
        df["bytes_per_pkt"] = df["sbytes"] / (df["spkts"].replace(0, np.nan))
        df["bytes_per_pkt"] = df["bytes_per_pkt"].fillna(0)
    if "spkts" in df.columns and "dur" in df.columns:
        df["pkts_per_sec"] = df["spkts"] / (df["dur"].replace(0, np.nan))
        df["pkts_per_sec"] = df["pkts_per_sec"].fillna(0)
    return df

def ensure_label(df):
    # ensure label is numeric 0/1
    if "label" not in df.columns:
        if "attack_cat" in df.columns:
            # UNSW sometimes uses 'Normal' capitalized
            df["label"] = (df["attack_cat"].astype(str).str.lower() != "normal").astype(int)
        else:
            raise ValueError("No label or attack_cat column found.")
    df["label"] = df["label"].astype(int)
    return df

def fit_encoders_and_scaler(train_df, categorical_cols):
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        train_df[col] = train_df[col].astype(str)
        train_df[col] = le.fit_transform(train_df[col])
        label_encoders[col] = le
    # fit scaler on all remaining feature columns except timestamp and label
    feature_cols = [c for c in train_df.columns if c not in ("timestamp","label")]
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].values)
    return label_encoders, scaler, feature_cols

def apply_encoders_and_scaler(df, categorical_cols, label_encoders, scaler, feature_cols):
    df = df.copy()
    # apply encoders
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).map(label_encoders[col].classes_.tolist().index) \
                     if False else None
    # safer apply: use mapping dicts
    for col, le in label_encoders.items():
        if col in df.columns:
            # map unseen categories to reserved index
            classes = list(le.classes_)
            mapping = {c:i for i,c in enumerate(classes)}
            reserved = len(classes)
            df[col] = df[col].astype(str).map(mapping).fillna(reserved).astype(int)
    # scale features using provided feature_cols ordering
    X = df[feature_cols].values
    X_scaled = scaler.transform(X)
    out = pd.DataFrame(X_scaled, columns=feature_cols, index=df.index)
    out["label"] = df["label"].values
    out["timestamp"] = df["timestamp"].values if "timestamp" in df.columns else pd.NaT
    return out

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading raw train/test CSVs...")
    train = pd.read_csv(TRAIN_RAW)
    test  = pd.read_csv(TEST_RAW)

    print("Adding timestamps (if missing) and basic features...")
    train = add_synthetic_timestamps_if_missing(train, start_time="2020-01-01 00:00:00")
    test  = add_synthetic_timestamps_if_missing(test, start_time="2021-01-01 00:00:00")

    train = basic_feature_engineering(train)
    test  = basic_feature_engineering(test)

    train = ensure_label(train)
    test  = ensure_label(test)

    # Save raw copies (clean)
    train.to_csv(os.path.join(OUT_DIR, "train_raw.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test_raw.csv"), index=False)
    print("Saved train_raw.csv and test_raw.csv")

    # find categorical cols (object/category)
    cat_cols = list(train.select_dtypes(include=["object","category"]).columns)
    cat_cols = [c for c in cat_cols if c not in ("timestamp","label")]
    print("Categorical columns:", cat_cols)

    # fit encoders and scaler on TRAIN only
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        train[col] = train[col].astype(str)
        train[col] = le.fit_transform(train[col])
        label_encoders[col] = le

    feature_cols = [c for c in train.columns if c not in ("timestamp","label")]
    scaler = StandardScaler()
    scaler.fit(train[feature_cols].values)

    # transform train & test
    train_proc = pd.DataFrame(scaler.transform(train[feature_cols].values), columns=feature_cols)
    train_proc["label"] = train["label"].values
    train_proc["timestamp"] = train["timestamp"].values

    # map categorical cols in test with reserved unseen index
    test2 = test.copy()
    for col, le in label_encoders.items():
        if col in test2.columns:
            mapping = {v:i for i,v in enumerate(le.classes_)}
            reserved = len(le.classes_)
            test2[col] = test2[col].astype(str).map(mapping).fillna(reserved).astype(int)

    test_proc = pd.DataFrame(scaler.transform(test2[feature_cols].values), columns=feature_cols)
    test_proc["label"] = test2["label"].values
    test_proc["timestamp"] = test2["timestamp"].values

    # Save processed
    train_proc.to_csv(os.path.join(OUT_DIR, "train_processed.csv"), index=False)
    test_proc.to_csv(os.path.join(OUT_DIR, "test_processed.csv"), index=False)
    print("Saved train_processed.csv and test_processed.csv")

    # Save combined processed_full.csv (optional)
    combined = pd.concat([train_proc, test_proc], ignore_index=True)
    combined.to_csv(os.path.join(OUT_DIR, "processed_full.csv"), index=False)
    print("Saved processed_full.csv (combined)")

    # Save models
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    # save label_encoders as mapping dicts for safe mapping later
    mappings = {c: list(le.classes_) for c, le in label_encoders.items()}
    joblib.dump(mappings, os.path.join(MODELS_DIR, "label_encoders.pkl"))
    print("Saved models/scaler.pkl and models/label_encoders.pkl")

if __name__ == "__main__":
    main()
