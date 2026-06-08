# dashboard.py
# Enhanced Streamlit dashboard for Cyber Attack Detection (UNSW-style)
# - Handles categorical encoding using saved label_encoders.pkl
# - Reorders incoming features to training column order
# - Safe "file send" simulation (heuristic) that does not run any malware

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import time
from datetime import datetime
from pathlib import Path
import os

st.set_page_config(page_title="Cyber Attack Detection", layout="wide")

# --------------------------------------------------------------------
# Helper: load model, scaler, label encoders, training columns
# --------------------------------------------------------------------
def load_model_and_scaler():
    MODEL_PATH = Path("models/linear_fast_augmented.pkl")
    SCALER_PATH = Path("models/scaler.pkl")
    LE_PATH = Path("models/label_encoders.pkl")
    TRAIN_SAMPLE = Path("data/processed/train_processed.csv")

    model = None
    scaler = None
    label_encoders = {}
    train_cols = []

    # load model and scaler if present
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        st.warning(f"Model not found at {MODEL_PATH}. Some features may not work.")

    if SCALER_PATH.exists():
        scaler = joblib.load(SCALER_PATH)
    else:
        st.warning(f"Scaler not found at {SCALER_PATH}.")

    # load label encoders if available
    if LE_PATH.exists():
        try:
            label_encoders = joblib.load(LE_PATH)
        except Exception:
            label_encoders = {}

    # read train column order for reordering
    if TRAIN_SAMPLE.exists():
        try:
            train_cols = [c for c in pd.read_csv(TRAIN_SAMPLE, nrows=1).columns
                          if c not in ("label", "timestamp")]
        except Exception:
            train_cols = []

    return model, scaler, label_encoders, train_cols

# --------------------------------------------------------------------
# Prepare features: encode categorical cols, add missing columns, reorder
# --------------------------------------------------------------------
def prepare_features(df_in, label_encoders, train_cols):
    df = df_in.copy()

    # strip whitespace from object columns
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()

    # Categorical columns we expect
    categorical_cols = [c for c in ("proto", "service", "state") if c in df.columns]

    # Apply saved label encoders if available, otherwise factorize
    for col in categorical_cols:
        if col in label_encoders and label_encoders[col] is not None:
            enc = label_encoders[col]
            try:
                classes = list(enc.classes_)
                mapping = {c: i for i, c in enumerate(classes)}
                df[col] = df[col].map(mapping).fillna(-1).astype(float)
            except Exception:
                df[col] = pd.factorize(df[col])[0].astype(float)
        else:
            df[col] = pd.factorize(df[col])[0].astype(float)

    # Ensure all expected training columns exist
    if train_cols:
        for c in train_cols:
            if c not in df.columns:
                df[c] = 0.0
        # Reorder to training order
        df = df[[c for c in train_cols if c in df.columns]].copy()
    else:
        # If we don't have train_cols, keep numeric columns and fill rest with 0
        pass

    # Convert all to numeric and fill NaN
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df.astype(float)

# --------------------------------------------------------------------
# Prediction helper
# --------------------------------------------------------------------
def predict_df(model, scaler, df_feat, threshold=0.7):
    # df_feat must be numeric and have same column count used when scaler was fitted
    X = df_feat.values
    # transform then predict
    Xs = scaler.transform(X)
    probs = model.predict_proba(Xs)[:, 1]
    preds = (probs >= threshold).astype(int)
    return probs, preds

# --------------------------------------------------------------------
# Safe simulation: filename heuristics + network flow sample
# --------------------------------------------------------------------
def file_suspicion_score(filename):
    filename = str(filename).lower()
    score = 0.0
    bad_ext = {"exe", "scr", "msi", "dll", "bat", "js", "vbs"}
    if "." in filename:
        ext = filename.rsplit(".", 1)[1]
        if ext in bad_ext:
            score += 0.6
    for kw in ("payload", "trojan", "dropper", "ransom", "malware", "hack", "keylogger"):
        if kw in filename:
            score += 0.25
    return min(score, 1.0)

def simulate_send_file_attack(model, scaler, filename_hint="malware.exe"):
    """
    SAFE: does not scan/execute files. Uses filename heuristics and a synthetic
    attack row (from data/processed/synthetic_attacks_2000.csv if present).
    """
    fscore = file_suspicion_score(filename_hint)

    synth_path = Path("data/processed/synthetic_attacks_2000.csv")
    net_prob = 0.0
    if synth_path.exists():
        df_synth = pd.read_csv(synth_path)
        feat_cols = [c for c in df_synth.columns if c not in ("label", "timestamp")]
        row = df_synth[feat_cols].sample(1, random_state=42)
        # If scaler/model present use them
        if scaler is not None and model is not None:
            Xs = scaler.transform(row.values)
            net_prob = float(model.predict_proba(Xs)[0, 1])
        else:
            net_prob = 0.9
    else:
        net_prob = 0.5

    fused_score = 0.5 * net_prob + 0.5 * fscore
    if fused_score >= 0.7:
        fused_label = "HIGH CONFIDENCE ATTACK 🚨"
    elif fused_score >= 0.4:
        fused_label = "SUSPICIOUS ⚠️"
    else:
        fused_label = "LIKELY SAFE ✅"

    # Append to alerts csv
    os.makedirs("data/alerts", exist_ok=True)
    outp = "data/alerts/simulated_alerts.csv"
    rec = {
        "file_name": filename_hint,
        "file_score": fscore,
        "network_prob": net_prob,
        "fused_score": fused_score,
        "fused_label": fused_label,
        "timestamp": datetime.utcnow().isoformat()
    }
    dfrec = pd.DataFrame([rec])
    if os.path.exists(outp):
        dfrec.to_csv(outp, mode="a", header=False, index=False)
    else:
        dfrec.to_csv(outp, index=False)

    return fscore, net_prob, fused_score, fused_label

# --------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex;align-items:center;gap:12px">
      <div style="font-size:28px;font-weight:700">🔐 Cyber Attack Detection — Dashboard</div>
      <div style="color:#666;font-size:14px">(UNSW-NB15 · ML + GAN augmentation)</div>
    </div>
    """, unsafe_allow_html=True
)

col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Controls")
    uploaded_file = st.file_uploader("Upload CSV (test/any)", type=["csv"])
    threshold = st.slider("Decision threshold", min_value=0.0, max_value=1.0, value=0.7, step=0.01)
    play_speed = st.slider("Playback speed (sec per row)", 0.01, 0.5, 0.05)
    sample_size = st.number_input("Max rows to show/play", min_value=10, max_value=20000, value=1000, step=10)
    simulate_btn = st.button("Play streaming demo")
    st.markdown("---")
    st.caption("Tip: Use data/processed/synthetic_attacks_2000.csv or data/processed/test_processed.csv.")
    if st.button("Open saved alerts"):
        try:
            alerts = pd.read_csv("data/alerts/simulated_alerts.csv")
            st.write(alerts.tail(20))
        except Exception:
            st.info("No alerts file found yet.")
    st.markdown("---")
    st.subheader("📤 Send File Attack Simulation")
    demo_filename = st.text_input("Enter a suspicious filename:", value="malware.exe")
    if st.button("Simulate Sending File to Friend"):
        model, scaler, label_encoders, train_cols = load_model_and_scaler()
        fscore, net_prob, fused_score, fused_label = simulate_send_file_attack(model, scaler, demo_filename)
        st.write("### Simulation Results")
        st.write(f"**File Suspicion Score:** {fscore:.2f}")
        st.write(f"**Network Attack Probability:** {net_prob:.2f}")
        st.write(f"**Combined Attack Score:** {fused_score:.2f}")
        st.write(f"## 🔎 Final Decision: **{fused_label}**")
        if "HIGH CONFIDENCE" in fused_label:
            st.error("🚨 ALERT: File-triggered cyber attack detected!")
        elif "SUSPICIOUS" in fused_label:
            st.warning("⚠️ Suspicious activity pattern detected.")
        else:
            st.success("✅ No strong indicators of attack.")

with col2:
    st.subheader("Data & Predictions")

    # Load model + scaler + encoders + train cols
    model, scaler, label_encoders, train_cols = load_model_and_scaler()

    # Choose data source
    if uploaded_file is not None:
        df_in = pd.read_csv(uploaded_file)
    else:
        try:
            df_in = pd.read_csv("data/processed/test_processed.csv")
        except Exception:
            # fallback to synthetic if test not present
            try:
                df_in = pd.read_csv("data/processed/synthetic_attacks_2000.csv")
            except Exception:
                st.error("No default data found. Upload a CSV or put test_processed.csv in data/processed/.")
                st.stop()

    st.write(f"Data loaded: {len(df_in)} rows — showing up to {sample_size}")

    # Prepare features (encode categorical, reorder)
    feat_cols = [c for c in df_in.columns if c not in ("label", "timestamp")]
    df_feat_raw = df_in[feat_cols].copy()
    df_feat = prepare_features(df_feat_raw, label_encoders, train_cols)
    df_sample = df_feat.head(sample_size).copy()

    # If scaler or model missing, show message
    if scaler is None or model is None:
        st.warning("Model or scaler not found. Predictions will be skipped.")
        st.dataframe(df_sample.head(10))
    else:
        # Predict
        probs, preds = predict_df(model, scaler, df_sample, threshold)
        out = df_sample.copy()
        out["Attack_Probability"] = probs
        out["Prediction"] = preds
        out["Prediction_Label"] = out["Prediction"].map({1: "ATTACK", 0: "NORMAL"})
        out_index = out.reset_index().rename(columns={"index": "orig_index"})

        # KPIs
        attack_count = int((out["Prediction"] == 1).sum())
        normal_count = int((out["Prediction"] == 0).sum())
        attack_pct = attack_count / max(1, len(out)) * 100

        k1, k2, k3 = st.columns(3)
        k1.metric("Rows inspected", len(out))
        k2.metric("Attacks detected", attack_count, delta=f"{attack_pct:.1f}% of rows")
        k3.metric("Threshold", f"{threshold:.2f}")

        # Plotly chart
        fig = px.line(out_index, x="orig_index", y="Attack_Probability",
                      title="Attack Probability over Rows", markers=True)
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        # Preview table with color
        st.markdown("*Preview (first 20 rows)*")
        preview_display = out_index.head(20)[["orig_index"] + list(df_sample.columns[:6]) + ["Attack_Probability", "Prediction_Label"]]
        # apply simple coloring via style -> convert to HTML is heavy; use st.dataframe with highlight
        def color_row(row):
            return ["background-color: #ffdddd" if row["Prediction_Label"] == "ATTACK" else "background-color: #ddffdd"] * len(row)
        styled = preview_display.style.apply(color_row, axis=1)
        st.dataframe(preview_display)

        # Download predictions
        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions CSV", csv_bytes, "predictions.csv", "text/csv")

        if st.button("Save predictions to data/alerts/simulated_alerts.csv"):
            rec = out.copy()
            rec["timestamp"] = datetime.utcnow().isoformat()
            os.makedirs("data/alerts", exist_ok=True)
            rec.to_csv("data/alerts/simulated_alerts.csv", index=False)
            st.success("Saved to data/alerts/simulated_alerts.csv")
            st.balloons()

# ---------------------------
# Streaming demo
# ---------------------------
if 'simulate_btn' in locals() and simulate_btn:
    # streaming code is handled in the main code path when user clicks Play streaming demo button
    pass

# If user pressed Play streaming demo, run streaming after the file section
if 'simulate_btn' in locals() and simulate_btn:
    st.info("Starting streaming demo — press Ctrl+C in terminal to stop if needed.")
else:
    # explicit streaming button handling (non-blocking)
    if simulate_btn:
        # rebuild df_sample and out if necessary
        if scaler is not None and model is not None:
            display_df = out.reset_index().rename(columns={"index": "row_idx"})
            max_rows = min(len(display_df), int(sample_size))
            play_placeholder = st.empty()
            alert_placeholder = st.empty()
            chart_placeholder = st.empty()

            x_vals = []
            y_vals = []
            for i in range(max_rows):
                row = display_df.iloc[i]
                x_vals.append(int(row["row_idx"]))
                y_vals.append(float(row["Attack_Probability"]))

                fig2 = px.line(x=x_vals, y=y_vals, labels={"x": "row", "y": "prob"}, title="Live Probability")
                fig2.update_traces(mode="lines+markers")
                chart_placeholder.plotly_chart(fig2, use_container_width=True)

                prob = y_vals[-1]
                label = "ATTACK 🚨" if prob >= threshold else "NORMAL ✅"
                color = "#ff4444" if prob >= threshold else "#e8f5e9"
                text = f"<div style='padding:12px;border-radius:8px;background:{color};font-weight:600'>Row {i} — Prob {prob:.3f} — {label}</div>"
                alert_placeholder.markdown(text, unsafe_allow_html=True)

                time.sleep(play_speed)

            st.success("Streaming demo finished")
            st.balloons()
        else:
            st.warning("Model or scaler missing; can't run streaming demo.")
