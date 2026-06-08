# make_real_final.py
import pandas as pd, joblib, json, os
from pathlib import Path

PRJ = Path.cwd()  # run from project dir
# or replace with the exact folder:
# PRJ = Path(r"C:\Users\vinut\OneDrive\Desktop\Cyber attak prediction system")

real_in = PRJ / "real_laptop_cleaned_fixed.csv"
train_processed = PRJ / "data/processed/train_processed.csv"
enc_path = PRJ / "models/label_encoders.pkl"

# Output
out_final = PRJ / "real_laptop_final.csv"
out_report = PRJ / "real_laptop_final_report.json"

for p in (real_in, train_processed, enc_path):
    if not p.exists():
        raise SystemExit(f"Required file missing: {p}\nMake sure this script runs from the project folder and those files exist.")

print("Loading files...")
df_real = pd.read_csv(real_in)
df_train = pd.read_csv(train_processed, nrows=1)   # used only for column order sanity-check
enc = joblib.load(enc_path)

print("Input shape:", df_real.shape)
print("Train columns (first 10):", df_train.columns.tolist()[:10])
print("Loaded encoders type:", type(enc))

# Expected feature order for prediction (37 features)
target_cols = [
    "dur","proto","service","state","spkts","dpkts","sbytes","dbytes","rate","sload","dload",
    "sloss","dloss","sinpkt","dinpkt","sjit","djit","swin","stcpb","dtcpb","dwin","tcprtt",
    "synack","ackdat","smean","dmean","trans_depth","response_body_len","ct_src_dport_ltm",
    "ct_dst_sport_ltm","is_ftp_login","ct_ftp_cmd","ct_flw_http_mthd","is_sm_ips_ports",
    "attack_cat","bytes_per_pkt","pkts_per_sec"
]

df = df_real.copy()

# 1) Force numeric columns where possible
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# 2) Encode categorical columns (proto, service, state, attack_cat)
def encode_using_enc(col):
    # enc can be dict-like (col->list) or sklearn-type objects
    if col not in df.columns:
        return
    if isinstance(enc, dict) and col in enc:
        val = enc[col]
        if isinstance(val, list):
            mapping = {v: i for i, v in enumerate(val)}
            df[col] = df[col].map(mapping).fillna(-1).astype(float)
        else:
            classes = getattr(val, "classes_", None)
            if classes is not None:
                mapping = {v: i for i, v in enumerate(classes)}
                df[col] = df[col].map(mapping).fillna(-1).astype(float)
            else:
                # fallback
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(float)
    else:
        # fallback: factorize to get stable numeric codes
        df[col] = pd.factorize(df[col])[0].astype(float)

for col in ("proto", "service", "state", "attack_cat"):
    encode_using_enc(col)

# 3) Compute bytes_per_pkt and pkts_per_sec if missing
if "bytes_per_pkt" not in df.columns or df["bytes_per_pkt"].isnull().any():
    s = df.get("sbytes", pd.Series([0]*len(df))).fillna(0)
    d = df.get("dbytes", pd.Series([0]*len(df))).fillna(0)
    sp = df.get("spkts", pd.Series([0]*len(df))).fillna(0)
    dp = df.get("dpkts", pd.Series([0]*len(df))).fillna(0)
    pkt_tot = (sp + dp).replace(0, 1.0)  # avoid division by 0
    df["bytes_per_pkt"] = (s + d) / pkt_tot

if "pkts_per_sec" not in df.columns or df["pkts_per_sec"].isnull().any():
    dur = df.get("dur", pd.Series([0.0]*len(df))).astype(float).fillna(0.0)
    pkt_tot = (df.get("spkts", pd.Series([0]*len(df))).fillna(0) +
               df.get("dpkts", pd.Series([0]*len(df))).fillna(0))
    dur_safe = dur.copy()
    dur_safe[dur_safe <= 0] = 0.001
    df["pkts_per_sec"] = pkt_tot / dur_safe

# 4) Ensure every target col exists (fill default)
for c in target_cols:
    if c not in df.columns:
        df[c] = -1.0 if c == "attack_cat" else 0.0

# 5) Reorder according to expected order (37 features)
df_final = df[target_cols].copy()

# 6) Make all numeric and fill NaNs (attack_cat -> -1, others 0)
for c in df_final.columns:
    if c == "attack_cat":
        df_final[c] = pd.to_numeric(df_final[c], errors='coerce').fillna(-1.0).astype(float)
    else:
        df_final[c] = pd.to_numeric(df_final[c], errors='coerce').fillna(0.0).astype(float)

# 7) Save final CSV and report
df_final.to_csv(out_final, index=False)
report = {
    "saved_to": str(out_final),
    "shape": df_final.shape,
    "proto_unique": df_final["proto"].unique().tolist()[:20],
    "state_unique": df_final["state"].unique().tolist()[:20],
    "attack_cat_unique": df_final["attack_cat"].unique().tolist()[:20]
}
with open(out_report, "w") as f:
    json.dump(report, f, indent=2)

print("Saved real_laptop_final.csv ->", out_final)
print("Saved report ->", out_report)
print("Done.")