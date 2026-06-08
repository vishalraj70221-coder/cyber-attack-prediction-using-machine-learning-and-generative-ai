import pandas as pd

real = pd.read_csv("data/processed/train_processed.csv")
fake = pd.read_csv("data/processed/synthetic_attacks_2000.csv")

# Ensure same column order
cols = real.columns
fake = fake[cols]

aug = pd.concat([real, fake], ignore_index=True)
aug = aug.sample(frac=1, random_state=42)  # shuffle

aug.to_csv("data/processed/train_augmented.csv", index=False)

print("Saved augmented dataset (real + GAN) -> data/processed/train_augmented.csv")
print("Original samples:", len(real))
print("Synthetic samples:", len(fake))
print("Total:", len(aug))
