# src/train_svm_fast.py
import pandas as pd
import joblib, os
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("Loading full train_processed.csv...")
df = pd.read_csv("data/processed/train_processed.csv", parse_dates=["timestamp"])
X = df.drop(columns=["label", "timestamp"], errors="ignore")
y = df["label"].astype(int)
print("Training data shape:", X.shape)

print("Training FAST linear classifier (SGDClassifier with log-loss)...")
clf = SGDClassifier(loss="log_loss", max_iter=2000, tol=1e-3, n_jobs=-1)
clf.fit(X, y)

print("\nLoading test data...")
df_test = pd.read_csv("data/processed/test_processed.csv", parse_dates=["timestamp"])
X_test = df_test.drop(columns=["label", "timestamp"], errors="ignore")
y_test = df_test["label"].astype(int)

print("\nEvaluating model...")
y_prob = clf.predict_proba(X_test)[:, 1]
y_pred = clf.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

try:
    print("\nROC AUC:", roc_auc_score(y_test, y_prob))
except:
    print("\nROC AUC could not be computed.")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/linear_fast_model.pkl")
print("\nSaved models/linear_fast_model.pkl")

# Save predictions for plotting
df_test["y_pred"] = y_pred
df_test["y_prob"] = y_prob
df_test.to_csv("data/processed/test_with_preds_fast.csv", index=False)
print("Saved data/processed/test_with_preds_fast.csv")
