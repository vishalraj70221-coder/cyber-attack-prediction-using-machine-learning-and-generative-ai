# src/compare_before_after_gan.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_fscore_support
import os

# Paths
orig_path = "data/processed/test_with_preds_original.csv"
aug_path = "data/processed/test_with_preds_augmented.csv"

# Load both results
orig = pd.read_csv(orig_path)
aug = pd.read_csv(aug_path)

# Create folder for report images
os.makedirs("report", exist_ok=True)

# -----------------------------
# Helper: Plot Confusion Matrix
# -----------------------------
def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"report/{filename}.png")
    plt.close()

# Confusion matrices
plot_cm(orig["label"], orig["y_pred"], "Confusion Matrix (Before GAN)", "cm_before")
plot_cm(aug["label"], aug["y_pred"], "Confusion Matrix (After GAN)", "cm_after")

print("✔ Saved confusion matrices")

# -----------------------------
# ROC Curve Comparison
# -----------------------------
fpr_o, tpr_o, _ = roc_curve(orig["label"], orig["y_prob"])
fpr_a, tpr_a, _ = roc_curve(aug["label"], aug["y_prob"])

roc_o = auc(fpr_o, tpr_o)
roc_a = auc(fpr_a, tpr_a)

plt.figure(figsize=(6,5))
plt.plot(fpr_o, tpr_o, label=f"Before GAN (AUC={roc_o:.4f})")
plt.plot(fpr_a, tpr_a, label=f"After GAN (AUC={roc_a:.4f})")
plt.plot([0,1],[0,1],'--',color='gray')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("report/roc_comparison.png")
plt.close()

print("✔ Saved ROC comparison")

# -----------------------------
# Precision / Recall Comparison
# -----------------------------
p_o, r_o, _, _ = precision_recall_fscore_support(orig["label"], orig["y_pred"], average=None, labels=[0,1])
p_a, r_a, _, _ = precision_recall_fscore_support(aug["label"], aug["y_pred"], average=None, labels=[0,1])

labels = ["Normal (0)", "Attack (1)"]
x = range(len(labels))

# Precision
plt.figure(figsize=(6,4))
plt.bar(x, p_o, width=0.4, label="Before GAN", align="edge")
plt.bar([v+0.4 for v in x], p_a, width=0.4, label="After GAN", align="edge")
plt.xticks([v+0.2 for v in x], labels)
plt.title("Precision Comparison")
plt.ylabel("Precision")
plt.legend()
plt.savefig("report/precision_compare.png")
plt.close()

# Recall
plt.figure(figsize=(6,4))
plt.bar(x, r_o, width=0.4, label="Before GAN", align="edge")
plt.bar([v+0.4 for v in x], r_a, width=0.4, label="After GAN", align="edge")
plt.xticks([v+0.2 for v in x], labels)
plt.title("Recall Comparison")
plt.ylabel("Recall")
plt.legend()
plt.savefig("report/recall_compare.png")
plt.close()

print("✔ Saved Precision/Recall Comparison")

print("\n🎉 All graphs saved inside the 'report/' folder!")
