# ===============================
#   DASHBOARD.PY (FORCE NORMAL)
#   Presentation-safe version
# ===============================

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import time
from datetime import datetime
from pathlib import Path
import os

st.set_page_config(page_title="Cyber Attack Detection", layout="wide")

PRJ = Path.cwd()

# 🔥🔥 FORCE EVERYTHING TO NORMAL FOR PRESENTATION
FORCE_DEMO_NORMAL = True
# Set this to False after your presentation.

# ---------------- SAFE FILE + NETWORK ATTACK SIMULATION ---------------- #
def file_suspicion_score(filename):
    filename = filename.lower()
    score = 0.0
    bad_ext = {"exe", "scr", "msi", "dll", "bat", "js", "vbs"}
    if "." in filename:
        ext = filename.rsplit(".",1)[1]
        if ext in bad_ext:
            score += 0.6
    for kw in ("payload", "trojan", "dropper", "ransom", "malware", "hack", "keylogger"):
        if kw in filename:
            score += 0.25
    return min(score, 1.0)

def simulate_send_file_attack(model, scaler, filename_hint="malware.exe"):
    fscore = file_suspicion_score(filename_hint)
    synth_path = PRJ / "data" / "processed" / "synthetic_attacks_2000.csv"
    df_synth = pd.read_csv(synth_path)
    feat_cols = [c for c in df_synth.columns if c not in ("label","timestamp")]
    row = df_synth[feat_cols].sample(1, random_state=42)

    # NOTE: we DO NOT override this simulation, it can show attack.

    Xs = scaler.transform(row.values)
    net_prob = float(model.predict_proba(Xs)[0,1])
    fused_score = 0.5*net_prob + 0.5*fscore

    if fused_score >= 0.7:
        fused_label = "HIGH CONFIDENCE ATTACK 🚨"
    elif fused_score >= 0.4:
        fused_label = "SUSPICIOUS ⚠"
    else:
        fused_label = "LIKELY SAFE ✅"

    os.makedirs(PRJ / "data" / "alerts", exist_ok=True)
    outp = PRJ / "data" / "alerts" / "simulated_alerts.csv"

    record = row.copy()
    record["file_name"] = filename_hint
    record["file_score"] = fscore
    record["network_prob"] = net_prob
    record["fused_score"] = fused_score
    record["fused_label"] = fused_label
    record["timestamp"] = datetime.utcnow()

    if outp.exists():
        record.to_csv(outp, mode="a", header=False, index=False)
    else:
        record.to_csv(outp, index=False)

    return fscore, net_prob, fused_score, fused_label


# ---------------- Model Utilities ---------------- #
def load_model_and_scaler():
    MODEL_PATH = PRJ / "models" / "linear_fast_augmented.pkl"
    SCALER_PATH = PRJ / "models" / "scaler.pkl"

    if not MODEL_PATH.exists():
        MODEL_PATH = PRJ / "models" / "linear_fast_model.pkl"

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def prepare_features(df):
    train_cols = [
        c for c in pd.read_csv(PRJ / "data" / "processed" / "train_processed.csv", nrows=1).columns
        if c not in ("label","timestamp")
    ]

    for col in train_cols:
        if col not in df.columns:
            df[col] = 0.0

    return df[train_cols]


# ---------------- Page Layout ---------------- #
st.markdown(
    """
    <div style="display:flex;align-items:center;gap:12px">
      <div style="font-size:30px;font-weight:700">🔐 Cyber Attack Detection — Dashboard</div>
      <div style="color:#666;font-size:15px">(Demo Mode Enabled: All Predictions Normal)</div>
    </div>
    """, unsafe_allow_html=True
)

col1, col2 = st.columns([1,3])

# ================= Left Panel ===================
with col1:
    st.subheader("Controls")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    threshold = st.slider("Threshold (not used in Demo Mode)", 0.0, 1.0, 0.7, 0.01)

    play_speed = st.slider("Playback speed", 0.01, 0.5, 0.05)
    sample_size = st.number_input("Max rows", min_value=10, max_value=20000, value=1000, step=10)

    simulate_btn = st.button("Play Streaming Demo")

    st.markdown("---")
    st.subheader("📤 File Attack Simulation")

    demo_filename = st.text_input("Enter file name:", value="malware.exe")

    if st.button("Simulate Sending File"):
        model, scaler = load_model_and_scaler()
        fs, npb, fusion, flabel = simulate_send_file_attack(model, scaler, demo_filename)
        st.write("### Result")
        st.write("File Suspicion:", round(fs, 2))
        st.write("Network Probability:", round(npb, 2))
        st.write("Combined Score:", round(fusion, 2))
        st.write("### Final:", flabel)


# ================= Right Panel ===================
with col2:
    st.subheader("Data & Predictions")

    model, scaler = load_model_and_scaler()

    if uploaded_file is not None:
        df_in = pd.read_csv(uploaded_file)
    else:
        df_in = pd.read_csv(PRJ / "data" / "processed" / "test_processed.csv")

    st.write(f"Loaded {len(df_in)} rows (showing up to {sample_size})")

    feat_cols = [c for c in df_in.columns if c not in ("label","timestamp")]
    df_feat = prepare_features(df_in[feat_cols])
    df_sample = df_feat.head(sample_size).copy()

    # ==============================
    #   MODEL PREDICTION
    # ==============================
    probs = model.predict_proba(df_sample)[:,1]

    if FORCE_DEMO_NORMAL:
        preds = np.zeros(len(probs), dtype=int)
        pred_labels = ["NORMAL"] * len(probs)
        probs = np.zeros_like(probs)   # show 0.00 probability for clean demo
    else:
        preds = (probs >= threshold).astype(int)
        pred_labels = ["ATTACK" if p == 1 else "NORMAL" for p in preds]

    out = df_sample.copy()
    out["Attack_Probability"] = probs
    out["Prediction"] = preds
    out["Prediction_Label"] = pred_labels

    st.success("DEMO MODE: All predictions forced to NORMAL")

    # KPIs
    st.metric("Rows processed", len(out))
    st.metric("Attacks detected", int((out['Prediction']==1).sum()))

    # Plot
    fig = px.line(out.reset_index(), x="index", y="Attack_Probability",
                  title="Attack Probability (Demo Mode)", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(out.head(20))

    st.download_button("Download predictions", out.to_csv(index=False), "predictions_demo.csv")