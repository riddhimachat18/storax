import pandas as pd
import numpy as np

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv("Dataset.csv")  

# Standardise column names (strip whitespace, lowercase)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("(", "").str.replace(")", "")
 
# Expected columns after cleaning:
# fruit, temp, humid_%, light_lux, co2_pmm, class

# Rename for convenience
df = df.rename(columns={
    "humid_%":   "humidity",
    "light_lux": "light",
    "co2_ppm":   "co2_ppm",
    "class":     "label"
})

# ── Normalise label values: treat BAD and Bad as the same class ──
df["label"] = df["label"].str.strip()          # remove any whitespace
df["label"] = df["label"].replace("BAD", "Bad") # collapse into single class

print("Labels after normalisation:", df["label"].value_counts())


print("Shape:", df.shape)
print(df.head())
print(df.dtypes)


# ── 2. Optimal storage temperatures & shelf lives (FAO / ICAR-CIPHET) ─────────
OPTIMAL = {
    #         (optimal_temp_°C, optimal_shelf_life_days)
    "Tomato":    (22, 14),
    "Orange":    (21, 56),
    "Banana":    (24, 14),
    "Pineapple": (22, 28),
}

Q10 = 2.0   # standard value for fresh produce


# ── 3. Engineered features ────────────────────────────────────────────────────

# 3a. temp_dev — absolute deviation from fruit-specific optimal temperature
df["optimal_temp"] = df["fruit"].map({k: v[0] for k, v in OPTIMAL.items()})
df["temp_dev"]     = (df["temp"] - df["optimal_temp"]).abs()

# 3b. any_light — binary flag: 1 if light exposure exceeds safe threshold
df["any_light"] = (df["light"] > 10).astype(int)

# 3c. light_co2_interaction — joint signal identified in EDA (Fig 5)
df["light_co2"] = df["light"] * df["co2_ppm"]


# ── 4. Synthetic regression target — shelf_life_days (Q10 model) ──────────────
df["optimal_shelf_life"] = df["fruit"].map({k: v[1] for k, v in OPTIMAL.items()})

# Q10 formula: shelf_life = optimal ÷ Q10^(temp_deviation / 10)
df["shelf_life_days"] = df["optimal_shelf_life"] / (Q10 ** (df["temp_dev"] / 10))

# Floor at 0 — shelf life cannot be negative
df["shelf_life_days"] = df["shelf_life_days"].clip(lower=0).round(2)

# After computing shelf_life_days, add realistic noise
np.random.seed(42)

# Noise = ±15% of the shelf life value (biological variability)
noise_fraction = 0.15
noise = np.random.normal(
    loc=0,
    scale=df["shelf_life_days"] * noise_fraction
)

df["shelf_life_days"] = (df["shelf_life_days"] + noise).clip(lower=0).round(2)

# Verify it looks realistic
print(df.groupby("fruit")["shelf_life_days"].describe().round(2))

# Drop the helper columns used only for computation
df = df.drop(columns=["optimal_temp", "optimal_shelf_life"])


# ── 5. Sanity checks ──────────────────────────────────────────────────────────
print("\n── Engineered feature sample ──")
print(df[["fruit", "temp", "temp_dev", "any_light", "light", "co2_ppm",
          "light_co2", "shelf_life_days"]].head(10))

print("\n── any_light distribution ──")
print(df["any_light"].value_counts())

print("\n── Null check ──")
print(df.isnull().sum())


# ── 6. Save ───────────────────────────────────────────────────────────────────
df.to_csv("storax_augmented.csv", index=False)
print("\n✓ Saved → storax_augmented.csv")
print("Final shape:", df.shape)
print("Columns:", df.columns.tolist())