# src/predict_with_model.py
import argparse
import joblib
import pandas as pd
import os
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="Path to model pickle (joblib/pkl)")
parser.add_argument("--scaler", required=True, help="Path to scaler pickle")
parser.add_argument("--test", default="data/processed/test_processed.csv", help="Test CSV")
parser.add_argument("--out", required=True, help="Output CSV path to save predictions")
parser.add_argument("--threshold", type=float, default=0.7, help="Decision threshold")
args = parser.parse_args()

print("Loading model:", args.model)
model = joblib.load(args.model) if args.model.endswith(".pkl") or args.model.endswith(".joblib") else joblib.load(args.model)
scaler = joblib.load(args.scaler)

print("Loading test data:", args.test)
df = pd.read_csv(args.test, parse_dates=["timestamp"])
X_test = df.drop(columns=["label","timestamp"], errors="ignore")
y_test = df["label"]

# scale
X_scaled = scaler.transform(X_test)

# predict
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X_scaled)[:,1]
else:
    # fallback to decision_function then min-max
    try:
        scores = model.decision_function(X_scaled)
        # map to (0,1) via logistic
        import numpy as np
        probs = 1/(1+np.exp(-scores))
    except:
        probs = model.predict(X_scaled)

preds = (probs >= args.threshold).astype(int)

df["y_prob"] = probs
df["y_pred"] = preds

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
df.to_csv(args.out, index=False)

print("Saved predictions to", args.out)
print("\nClassification report (threshold {:.2f}):".format(args.threshold))
print(classification_report(y_test, preds))
print("Confusion matrix:")
print(confusion_matrix(y_test, preds))
try:
    print("ROC AUC:", roc_auc_score(y_test, probs))
except Exception as e:
    print("ROC AUC error:", e)
