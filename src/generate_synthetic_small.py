# src/generate_synthetic_small.py
"""
Load small generator and create synthetic attack samples (n_samples).
Inverse-scales them to original feature ranges and saves a CSV.
"""
import os, numpy as np, pandas as pd, torch
from train_gan_small import Generator, LATENT_DIM  # reuse class

OUT_DIR = "models/gan_small"
GEN_PATH = os.path.join(OUT_DIR, "generator.pt")
if not os.path.exists(GEN_PATH):
    raise FileNotFoundError("Generator model not found. Run train_gan_small.py first.")

data_min = np.load(os.path.join(OUT_DIR, "data_min.npy"))
data_max = np.load(os.path.join(OUT_DIR, "data_max.npy"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
G = Generator(LATENT_DIM, out_dim=data_min.shape[0]).to(DEVICE)
G.load_state_dict(torch.load(GEN_PATH, map_location=DEVICE))
G.eval()

n_samples = 2000
z = torch.randn(n_samples, LATENT_DIM, device=DEVICE)
with torch.no_grad():
    fake = G(z).cpu().numpy()

# inverse scale from [-1,1] to original
fake_rescaled = (fake + 1.0) / 2.0 * (data_max - data_min + 1e-8) + data_min
fake_df = pd.DataFrame(fake_rescaled, columns=pd.read_csv("data/processed/train_processed.csv").drop(columns=["label","timestamp"]).columns)
fake_df["label"] = 1
fake_df["timestamp"] = pd.Timestamp("2021-01-01")

os.makedirs("data/processed", exist_ok=True)
out_path = "data/processed/synthetic_attacks_2000.csv"
fake_df.to_csv(out_path, index=False)
print("Saved synthetic attacks to", out_path)
