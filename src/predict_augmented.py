import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# Load model + scaler (correct paths)
model = joblib.load("models/linear_fast_augmented.pkl")
scaler = joblib.load("models/augmented/scaler_fast_aug.pkl")


# Load test set
df = pd.read_csv("data/processed/test_processed.csv")

X = df.drop(columns=["label", "timestamp"])
y = df["label"]

# scale
X_scaled = scaler.transform(X)

# predict
probs = model.predict_proba(X_scaled)[:, 1]
preds = (probs >= 0.7).astype(int)

print("\nPrediction complete!\n")
print("Classification Report:")
print(classification_report(y, preds))

print("\nConfusion Matrix:")
print(confusion_matrix(y, preds))
