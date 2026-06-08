import pandas as pd

df = pd.read_csv("data/processed/real_laptop_network.csv")

print("rows, cols:", df.shape)
print("\n=== DATA TYPES (first 15) ===")
print(df.dtypes.head(15))

print("\n=== FIRST ROW ===")
print(df.head(1).T)