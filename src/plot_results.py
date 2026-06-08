# src/plot_results.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix
)
import os

# Load predictions (from fast model)
df = pd.read_csv("data/processed/test_with_preds_fast.csv", parse_dates=["timestamp"])

os.makedirs("report", exist_ok=True)

# ======== Confusion Matrix ========
cm = confusion_matrix(df["label"], df["y_pred"])
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title("Confusion Matrix - Fast Model")
plt.savefig("report/confusion_matrix_fast.png", bbox_inches="tight")
plt.close()

# ======== ROC Curve ========
fpr, tpr, _ = roc_curve(df["label"], df["y_prob"])
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fast Model")
plt.legend()
plt.savefig("report/roc_fast.png", bbox_inches="tight")
plt.close()

# ======== Precision-Recall Curve ========
prec, rec, _ = precision_recall_curve(df["label"], df["y_prob"])

plt.figure(figsize=(6,4))
plt.plot(rec, prec)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.savefig("report/pr_fast.png", bbox_inches="tight")
plt.close()

# ======== Timeline Plot ========
if "timestamp" in df.columns:
    df = df.sort_values("timestamp")
    timeline = df.set_index("timestamp").resample("1Min").agg({
        "y_prob": "mean",
        "label": "sum"
    })

    plt.figure(figsize=(12,6))
    plt.plot(timeline.index, timeline["y_prob"], label="Mean Attack Probability")
    plt.title("Attack Probability Over Time")
    plt.xlabel("Time")
    plt.ylabel("Probability")
    plt.savefig("report/timeline_prob_fast.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12,6))
    plt.bar(timeline.index, timeline["label"], width=0.03)
    plt.title("Attack Count Per Minute")
    plt.xlabel("Time")
    plt.ylabel("Count")
    plt.savefig("report/timeline_attackcount_fast.png", bbox_inches="tight")
    plt.close()

print("All plots generated successfully in /report folder!")
