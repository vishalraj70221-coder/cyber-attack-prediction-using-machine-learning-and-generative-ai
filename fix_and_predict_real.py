# fix_and_predict_real.py
import pandas as pd
import joblib
import math
from pathlib import Path

print("1) Loading cleaned CSV...")
in_path = Path("real_laptop_cleaned.csv")
if not in_path.exists():
    raise SystemExit("ERROR: real_laptop_cleaned.csv not found. Run fix_real_data.py first.")

df = pd.read_csv(in_path)
print("rows, cols:", df.shape)

# Detect any non-numeric entries per column
print("\n2) Scanning for non-numeric values (showing up to 10 rows per column)...")
bad_cells = {}
for col in df.columns:
    # try convert column to numeric (coerce)
    conv = pd.to_numeric(df[col], errors='coerce')
    # cells that become NaN but weren't originally NaN are non-numeric strings
    mask_non_numeric = conv.isna() & ~df[col].isna()
    if mask_non_numeric.any():
        rows = df.index[mask_non_numeric].tolist()[:10]
        vals = df.loc[rows, col].astype(str).tolist()
        bad_cells[col] = {"count": int(mask_non_numeric.sum()), "sample_rows": rows, "sample_values": vals}
        print(f" - {col}: {bad_cells[col]['count']} non-numeric (sample: {bad_cells[col]['sample_values']})")

if not bad_cells:
    print("No non-numeric cells found — all good.")
else:
    print("\n3) Replacing non-numeric values with -1.0 (numeric fallback).")
    # Replace non-numeric with -1 and convert columns to float
    for col in bad_cells:
        df[col] = pd.to_numeric(df[col], errors='coerce')  # convert where possible
        df[col] = df[col].fillna(-1.0).astype(float)
    # Save a fixed CSV backup
    out_fix = Path("real_laptop_cleaned_fixed.csv")
    df.to_csv(out_fix, index=False)
    print("Saved fixed CSV ->", out_fix)

# If there were no bad cells, still ensure all columns are numeric
if not bad_cells:
    # force convert all columns to numeric (if already numeric this is fine)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(-1.0).astype(float)
    df.to_csv("real_laptop_cleaned_fixed.csv", index=False)
    print("Saved (converted) CSV -> real_laptop_cleaned_fixed.csv")

# Now run prediction using model + scaler
print("\n4) Loading model & scaler and making predictions...")
M = Path("models/linear_fast_augmented.pkl")
S = Path("models/scaler.pkl")
if not M.exists() or not S.exists():
    raise SystemExit("ERROR: model/scaler missing in models/ folder.")

model = joblib.load(M)
scaler = joblib.load(S)

X = df.values
try:
    Xs = scaler.transform(X)
except Exception as e:
    print("ERROR during scaler.transform():", e)
    raise

probs = model.predict_proba(Xs)[:,1]
preds = (probs >= 0.7).astype(int)

out = pd.DataFrame(df)  # numeric features
out["attack_prob"] = probs
out["pred"] = preds
out["pred_label"] = out["pred"].map({1:"ATTACK", 0:"NORMAL"})

out.to_csv("real_laptop_predictions_fixed.csv", index=False)
print("\nSaved predictions -> real_laptop_predictions_fixed.csv")

print("\n=== PROBABILITY SUMMARY ===")
print(pd.Series(probs).describe())

print("\nTop 10 rows by probability:")
print(out[["attack_prob","pred_label"]].sort_values("attack_prob", ascending=False).head(10).to_string())

print("\nCounts:")
print(out["pred_label"].value_counts())