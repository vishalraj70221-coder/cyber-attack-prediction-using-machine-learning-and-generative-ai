# src/apply_threshold_and_alerts.py
import pandas as pd
import os
THR = 0.7  # recommended threshold

df = pd.read_csv("data/processed/test_with_preds_fast.csv", parse_dates=["timestamp"])
df["is_alert"] = (df["y_prob"] >= THR).astype(int)

# Alerts summary: timestamp, src-like columns if available, prob, pred, top features not included here
alerts = df[df["is_alert"] == 1].copy()
alerts = alerts.reset_index(drop=True)

# Save alerts and an alerts-per-minute aggregation for plotting/demo
os.makedirs("data/alerts", exist_ok=True)
alerts.to_csv("data/alerts/alerts_thr_{:.2f}.csv".format(THR), index=False)

agg = df.set_index("timestamp").resample("1Min").agg({
    "y_prob":"mean",
    "is_alert":"sum",
    "label":"sum"
}).fillna(0)
agg.to_csv("data/alerts/alerts_timeline_thr_{:.2f}.csv".format(THR))

print("Saved alerts (rows):", len(alerts))
print("Alerts file: data/alerts/alerts_thr_{:.2f}.csv".format(THR))
print("Timeline file: data/alerts/alerts_timeline_thr_{:.2f}.csv".format(THR))
