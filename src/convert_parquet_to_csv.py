import pandas as pd

# Load parquet files
train = pd.read_parquet("data/raw/UNSW_NB15_training-set.parquet")
test = pd.read_parquet("data/raw/UNSW_NB15_testing-set.parquet")

# Save as CSV
train.to_csv("data/raw/UNSW_train.csv", index=False)
test.to_csv("data/raw/UNSW_test.csv", index=False)

print("Conversion completed!")
