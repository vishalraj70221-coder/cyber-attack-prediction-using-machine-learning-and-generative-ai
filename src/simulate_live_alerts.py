# src/simulate_live_alerts.py
import pandas as pd
import time
from datetime import datetime
THR = 0.7
df = pd.read_csv("data/processed/test_with_preds_fast.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

blocked = set()
for idx, row in df.iterrows():
    # simple display in console; in a notebook you'd update HTML/Plotly
    prob = row["y_prob"]
    label = row["label"]
    ts = row["timestamp"]
    src = row.get("src_ip", "unknown")
    if prob >= THR and src not in blocked:
        print(f"[{ts}] 🔴 ALERT: src={src} prob={prob:.3f} (take action!)")
        # simulate prevention action (example)
        blocked.add(src)
    else:
        # print normal line for low verbosity
        if idx % 500 == 0:
            print(f"[{ts}] ok  prob={prob:.3f}  label={label}")
    # small sleep to simulate streaming (reduce for demo)
    time.sleep(0.02)
