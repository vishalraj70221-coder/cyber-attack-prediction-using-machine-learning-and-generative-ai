# src/show_columns.py
import pandas as pd
p = "data/raw/UNSW_full.csv"
print("Reading:", p)
df = pd.read_csv(p, nrows=5)
print("Columns:", list(df.columns))
print("\nFirst 5 rows:\n", df.head().to_string(index=False))
