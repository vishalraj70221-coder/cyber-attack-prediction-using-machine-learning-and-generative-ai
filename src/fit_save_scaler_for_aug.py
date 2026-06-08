# src/fit_save_scaler_for_aug.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

train_path = "data/processed/train_augmented.csv"
if not os.path.exists(train_path):
    raise SystemExit(f"{train_path} not found. Run augment_training.py first.")

df = pd.read_csv(train_path)
X = df.drop(columns=["label", "timestamp"], errors="ignore")

scaler = StandardScaler()
scaler.fit(X.values)  # fit on the augmented training features

os.makedirs("models/augmented", exist_ok=True)
joblib.dump(scaler, "models/augmented/scaler_fast_aug.pkl")
print("Saved scaler to models/augmented/scaler_fast_aug.pkl")
print("Scaler fitted on columns:", list(X.columns))
