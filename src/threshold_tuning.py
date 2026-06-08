# src/threshold_tuning.py
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/processed/test_with_preds_fast.csv", parse_dates=["timestamp"])

y_true = df["label"]
probs = df["y_prob"]

thresholds = [0.5, 0.6, 0.7, 0.8]

for thr in thresholds:
    print("\n==============================")
    print("Threshold:", thr)
    print("==============================")
    
    y_pred_thr = (probs >= thr).astype(int)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_thr, digits=4))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred_thr))
