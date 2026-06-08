# src/combine_csvs.py
import pandas as pd

train = pd.read_csv("data/raw/UNSW_train.csv")
test = pd.read_csv("data/raw/UNSW_test.csv")

df = pd.concat([train, test], ignore_index=True)
out = "data/raw/UNSW_full.csv"
df.to_csv(out, index=False)
print("Saved combined file:", out)
print("Rows:", len(df))
