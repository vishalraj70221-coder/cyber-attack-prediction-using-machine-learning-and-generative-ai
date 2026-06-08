# src/train_gan_small.py
"""
Train a small GAN on attack-only rows (max_samples=2000).
Saves generator and discriminator to models/gan_small/.
Works on CPU or GPU if available.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# PARAMETERS
MAX_SAMPLES = 2000
LATENT_DIM = 32
BATCH = 64
EPOCHS = 100
LR = 2e-4
OUT_DIR = "models/gan_small"

# ---- Load attack samples from processed train file ----
train_path = "data/processed/train_processed.csv"
if not os.path.exists(train_path):
    raise FileNotFoundError(f"{train_path} not found. Run preprocessing / create_clean_splits first.")

df = pd.read_csv(train_path, parse_dates=["timestamp"])
attack_df = df[df["label"] == 1].drop(columns=["label","timestamp"], errors="ignore")
if attack_df.shape[0] == 0:
    raise RuntimeError("No attack rows found in train_processed.csv")

# limit to MAX_SAMPLES (random sample for diversity)
attack_df = attack_df.sample(n=min(MAX_SAMPLES, len(attack_df)), random_state=42).reset_index(drop=True)
data = attack_df.values.astype(np.float32)

# store scaler stats for inverse transform later
data_min = data.min(axis=0)
data_max = data.max(axis=0)

# scale to [-1,1]
data = 2 * (data - data_min) / (data_max - data_min + 1e-8) - 1.0

input_dim = data.shape[1]
print("Attack samples used:", data.shape)

# convert to torch tensor
dataset = torch.tensor(data)

# ---- Simple Generator/Discriminator ----
class Generator(nn.Module):
    def __init__(self, latent_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
            nn.Tanh()
        )
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

G = Generator(LATENT_DIM, input_dim).to(DEVICE)
D = Discriminator(input_dim).to(DEVICE)

g_opt = torch.optim.Adam(G.parameters(), lr=LR)
d_opt = torch.optim.Adam(D.parameters(), lr=LR)
loss_fn = nn.BCELoss()

# move dataset to device for faster operations (if GPU)
dataset = dataset.to(DEVICE)

print("Starting training...")
for epoch in range(1, EPOCHS+1):
    # simple mini-batch: sample random indices
    idx = np.random.randint(0, dataset.shape[0], BATCH)
    real = dataset[idx].to(DEVICE)

    # Train Discriminator
    z = torch.randn(BATCH, LATENT_DIM, device=DEVICE)
    fake = G(z)

    D_real = D(real)
    D_fake = D(fake.detach())

    d_loss = loss_fn(D_real, torch.ones_like(D_real)) + loss_fn(D_fake, torch.zeros_like(D_fake))

    d_opt.zero_grad()
    d_loss.backward()
    d_opt.step()

    # Train Generator
    z = torch.randn(BATCH, LATENT_DIM, device=DEVICE)
    fake = G(z)
    D_fake_g = D(fake)
    g_loss = loss_fn(D_fake_g, torch.ones_like(D_fake_g))

    g_opt.zero_grad()
    g_loss.backward()
    g_opt.step()

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch}/{EPOCHS}  D_loss={d_loss.item():.4f}  G_loss={g_loss.item():.4f}")

# save models and scaler stats
os.makedirs(OUT_DIR, exist_ok=True)
torch.save(G.state_dict(), os.path.join(OUT_DIR, "generator.pt"))
torch.save(D.state_dict(), os.path.join(OUT_DIR, "discriminator.pt"))
np.save(os.path.join(OUT_DIR, "data_min.npy"), data_min)
np.save(os.path.join(OUT_DIR, "data_max.npy"), data_max)
print("Saved GAN models to", OUT_DIR)
