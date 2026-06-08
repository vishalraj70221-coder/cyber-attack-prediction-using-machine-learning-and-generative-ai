# predict_real_final.py
import pandas as pd, joblib
from pathlib import Path
PRJ = Path.cwd()
Xfile = PRJ / "real_laptop_final.csv"
model_path = PRJ / "models" / "linear_fast_augmented.pkl"   # or linear_fast_model.pkl
scaler_path = PRJ / "models" / "scaler.pkl"

df = pd.read_csv(Xfile)
scaler = joblib.load(scaler_path)
model = joblib.load(model_path)

X = df.values
Xs = scaler.transform(X)
probs = model.predict_proba(Xs)[:,1]
preds = (probs >= 0.7).astype(int)

out = df.copy()
out["attack_prob"] = probs
out["pred_label"] = ["ATTACK" if p==1 else "NORMAL" for p in preds]
out.to_csv(PRJ / "real_laptop_predictions.csv", index=False)

print("Saved predictions -> real_laptop_predictions.csv")
print("Counts:\n", out["pred_label"].value_counts())
print("Probability summary:\n", out["attack_prob"].describe())
print("Top 10 rows by probability:\n", out.sort_values("attack_prob", ascending=False).head(10)[["attack_prob","pred_label"]])