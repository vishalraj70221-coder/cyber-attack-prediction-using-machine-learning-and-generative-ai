# src/fix_leak_and_resplit.py
"""
Fix train/test leakage:
- Load processed_full.csv
- Drop 'attack_cat' from features (do NOT use it for modeling)
- Remove any exact duplicate rows across features between a prospective train/test split
- Create a clean stratified train/test split (no overlap)
- Scale features and save train_processed.csv, test_processed.csv, scaler and encoders
- Verify zero overlap
"""
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROC = "data/processed/processed_full.csv"
OUT_DIR = "data/processed"
MODELS_DIR = "models"

print("Loading", PROC)
df = pd.read_csv(PROC, parse_dates=["timestamp"])

# 1) Drop attack_cat from feature set (keep for analysis but not for ML)
if "attack_cat" in df.columns:
    print("Dropping 'attack_cat' from features (will keep as analysis column).")
    # if you want to keep the column in processed_full.csv for reporting, do not remove it from df_saved
    # But we'll drop it from the feature set used for splitting/scaling.
    # Save a copy for reporting if you want
    df_report = df.copy()
    df = df.drop(columns=["attack_cat"])

# 2) Identify feature columns to use for dedupe / hashing (exclude label and timestamp)
cols = [c for c in df.columns if c not in ("timestamp","label")]
print("Number of rows before dedupe:", len(df))

# 3) Remove exact duplicates within full dataset (optional)
df = df.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
print("Number of rows after dropping duplicates within full:", len(df))

# 4) Now do an initial random stratified split (we will ensure no overlap by construction)
# But to be extra safe, we will shuffle and then stratify-split
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df["label"])
print("Train rows:", len(train_df), "Test rows:", len(test_df))

# 5) As a safety check, ensure no exact row-level overlap between train and test
def row_hashes(df_in, cols_list):
    # build string hash; faster than md5 for our purpose
    return df_in[cols_list].astype(str).agg('-'.join, axis=1)

train_hash = set(row_hashes(train_df, cols))
test_hash = row_hashes(test_df, cols)
overlap = sum(test_hash.isin(train_hash))
print("Exact overlap after split (should be 0):", overlap)
if overlap != 0:
    # If overlap still >0 (rare because we dropped duplicates), remove those test rows and resample
    print("Overlap detected — removing overlapping rows from test and re-sampling.")
    overlap_mask = test_hash.isin(train_hash)
    test_df = test_df[~overlap_mask].reset_index(drop=True)
    # If removing made test too small, resample from the remaining train rows (stratified)
    needed = int(0.3 * len(df)) - len(test_df)
    if needed > 0:
        extra = train_df.groupby("label", group_keys=False).apply(lambda x: x.sample(min(len(x), needed), random_state=1))
        test_df = pd.concat([test_df, extra]).reset_index(drop=True)
    print("New test size:", len(test_df))
    # re-check
    test_hash = row_hashes(test_df, cols)
    overlap = sum(test_hash.isin(train_hash))
    print("Overlap after remediation:", overlap)

# 6) Prepare scaler: fit on train features (exclude timestamp,label)
feature_cols = cols[:]  # already excludes timestamp,label
X_train = train_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()

scaler = StandardScaler()
scaler.fit(X_train.values)

X_train_scaled = scaler.transform(X_train.values)
X_test_scaled = scaler.transform(X_test.values)

train_proc = pd.DataFrame(X_train_scaled, columns=feature_cols)
train_proc["label"] = train_df["label"].values
train_proc["timestamp"] = train_df["timestamp"].values

test_proc = pd.DataFrame(X_test_scaled, columns=feature_cols)
test_proc["label"] = test_df["label"].values
test_proc["timestamp"] = test_df["timestamp"].values

os.makedirs(OUT_DIR, exist_ok=True)
train_proc.to_csv(os.path.join(OUT_DIR, "train_processed.csv"), index=False)
test_proc.to_csv(os.path.join(OUT_DIR, "test_processed.csv"), index=False)
print("Saved cleaned train_processed.csv and test_processed.csv")

# Save scaler
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
print("Saved scaler to", os.path.join(MODELS_DIR, "scaler.pkl"))

# 7) Final verification: compute exact overlap again on processed numeric frames
train_hash = set(train_proc[feature_cols].astype(str).agg('-'.join, axis=1))
test_hash = test_proc[feature_cols].astype(str).agg('-'.join, axis=1)
overlap_final = sum(test_hash.isin(train_hash))
print("Final exact overlap (should be 0):", overlap_final)
