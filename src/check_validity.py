import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import SGDClassifier

print("\n=== CHECK 1: Columns in processed train file ===")
df = pd.read_csv("data/processed/train_processed.csv", nrows=1)
print(df.columns.tolist())

print("\n=== CHECK 2: Checking train/test overlap ===")
train = pd.read_csv("data/processed/train_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

cols = [c for c in train.columns if c not in ("timestamp","label")]
train_hashes = train[cols].astype(str).agg('-'.join, axis=1)
test_hashes  = test[cols].astype(str).agg('-'.join, axis=1)

overlap = test_hashes.isin(train_hashes).sum()
print("Number of identical rows in both train and test:", overlap)

print("\n=== CHECK 3: Cross-validation estimate (50k sample) ===")
sample = train.sample(50000, random_state=42)
X_sample = sample.drop(columns=["label","timestamp"])
y_sample = sample["label"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3)
scores = cross_val_score(clf, X_sample, y_sample, cv=cv, scoring="f1", n_jobs=-1)

print("F1 scores:", scores)
print("Mean F1:", scores.mean())
