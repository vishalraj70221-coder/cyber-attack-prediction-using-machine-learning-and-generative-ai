import pandas as pd

df = pd.read_csv("data/processed/train_processed.csv", nrows=1)
print(df.columns.tolist())
