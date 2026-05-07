import pandas as pd
import numpy as np
import tensorflow as tf

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

df = pd.read_csv("storax_augmented.csv")

accounting = {"step": [], "rows": [], "dropped": [], "reason": []}

def log(step, current_df, dropped=0, reason="—"):
    accounting["step"].append(step)
    accounting["rows"].append(len(current_df))
    accounting["dropped"].append(dropped)
    accounting["reason"].append(reason)
    print(f"[{step}] rows={len(current_df)}  dropped={dropped}  ({reason})")

log("Raw load", df)

# ── Outlier removal: Banana-B CO2 anomaly (10–30 ppm) ──
mask_co2 = ~((df["fruit"] == "Banana") & (df["label"] == "Bad") & (df["co2_ppm"] < 50))
dropped = len(df) - mask_co2.sum()
df = df[mask_co2].copy()
log("Remove Banana-B CO2 anomaly", df, dropped, "CO2 < 50 ppm in Banana-Bad: likely sensor error")

# ── Outlier removal: Banana-B humidity outliers near 75% ──
mask_hum = ~((df["fruit"] == "Banana") & (df["label"] == "Bad") & (df["humidity"] < 80))
dropped = len(df) - mask_hum.sum()
df = df[mask_hum].copy()
log("Remove Banana-B humidity outlier", df, dropped, "Humidity < 80% in Banana-Bad: anomalous cluster")

# ── Final check: no nulls ──
null_count = df.isnull().sum().sum()
log("Null check", df, null_count, "null values" if null_count > 0 else "no nulls found")

df.to_csv("storax_cleaned.csv", index=False)
print(f"✓ Saved cleaned dataset → storax_cleaned.csv ({len(df)} rows)")

# ── Data accounting table ──
accounting_df = pd.DataFrame(accounting)
print("\n── Data Accounting Table ──")
print(accounting_df.to_string(index=False))