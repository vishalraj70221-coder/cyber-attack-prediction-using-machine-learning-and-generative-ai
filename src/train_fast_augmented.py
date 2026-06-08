# src/train_fast_augmented.py
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

print("Loading augmented training data...")
train = pd.read_csv("data/processed/train_augmented.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# Separate inputs and target
X_train = train.drop(columns=["label", "timestamp"])
y_train = train["label"]

X_test = test.drop(columns=["label", "timestamp"])
y_test = test["label"]

print("Training FAST linear classifier on REAL + GAN ATTACKS...")
model = SGDClassifier(loss="log_loss", max_iter=1000)

model.fit(X_train, y_train)

print("Evaluating...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC AUC:", roc_auc_score(y_test, y_prob))

print("\nSaving final augmented model...")
joblib.dump(model, "models/linear_fast_augmented.pkl")

print("Done! Model saved → models/linear_fast_augmented.pkl")
