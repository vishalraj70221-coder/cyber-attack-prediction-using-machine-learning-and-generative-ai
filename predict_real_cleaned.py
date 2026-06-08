# predict_real_cleaned.py
import pandas as pd
import joblib
from pathlib import Path

print("Loading cleaned data...")
in_path = Path("real_laptop_cleaned.csv")
if not in_path.exists():
    raise SystemExit("ERROR: real_laptop_cleaned.csv not found in project root.")

df = pd.read_csv(in_path)
print("rows, cols:", df.shape)

# Load model & scaler
M = Path("models/linear_fast_augmented.pkl")
S = Path("models/scaler.pkl")
if not M.exists() or not S.exists():
    raise SystemExit("ERROR: model/scaler missing in models/ folder.")

model = joblib.load(M)
scaler = joblib.load(S)

# Take the feature columns in the same order as the cleaned file (should match train cols)
X = df.values  # cleaned file already ordered to match training columns

# scale and predict
Xs = scaler.transform(X)
probs = model.predict_proba(Xs)[:,1]
preds = (probs >= 0.7).astype(int)  # default threshold 0.7

# attach and save
out = df.copy()
out["attack_prob"] = probs
out["pred"] = preds
out["pred_label"] = out["pred"].map({1:"ATTACK", 0:"NORMAL"})

out.to_csv("real_laptop_predictions.csv", index=False)
print("Saved predictions -> real_laptop_predictions.csv")

# Print summary to the console
print("\n=== PROBABILITY SUMMARY ===")
print(pd.Series(probs).describe())

print("\nTop 10 rows by probability:")
print(out[["attack_prob","pred_label"]].sort_values("attack_prob", ascending=False).head(10).to_string())

print("\nCounts:")
print(out["pred_label"].value_counts())