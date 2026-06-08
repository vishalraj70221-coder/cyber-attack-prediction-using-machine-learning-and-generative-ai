import pandas as pd
import joblib

print("Loading converted real dataset...")
df = pd.read_csv("data/processed/real_laptop_network.csv")
print("Loaded:", df.shape)

# Step 1 — Load label encoders (actually lists of classes)
le_path = "models/label_encoders.pkl"
label_encoders = joblib.load(le_path)
print("\nLoaded label encoders:", label_encoders.keys())

# Step 2 — Apply encoding using list-based mapping
for col in ("proto", "service", "state"):
    if col in df.columns:
        enc = label_encoders.get(col)
        if enc is not None:
            print(f"Encoding column: {col} using class list of length {len(enc)}")
            classes = enc  # list of possible values
            mapping = {c: i for i, c in enumerate(classes)}
            df[col] = df[col].map(mapping).fillna(-1).astype(float)
        else:
            print(f"No encoder found for {col}, factorizing")
            df[col] = pd.factorize(df[col])[0].astype(float)

# Step 3 — reorder columns to match training set
print("\nAligning columns to training format...")
train_cols = [
    c for c in pd.read_csv("data/processed/train_processed.csv", nrows=1).columns
    if c not in ("label", "timestamp")
]

# Add missing columns
for c in train_cols:
    if c not in df.columns:
        df[c] = 0.0

# Reorder
df = df[train_cols]

# Save
df.to_csv("real_laptop_cleaned.csv", index=False)
print("\nDONE! Saved cleaned numeric dataset → real_laptop_cleaned.csv")