import pandas as pd

df = pd.read_csv("storax_augmented.csv")

print("Columns:", df.columns.tolist())
print("\nUnique fruits:", df["fruit"].unique() if "fruit" in df.columns else "NO FRUIT COLUMN")
print("Unique labels:", df["label"].unique() if "label" in df.columns else "NO LABEL COLUMN")

print("\nSample of Banana rows:")
if "fruit" in df.columns and "label" in df.columns:
    banana_bad = df[(df["fruit"] == "Banana") & (df["label"] == "Bad")]
    print(f"  Banana-Bad count: {len(banana_bad)}")
    print(banana_bad[["fruit", "label", "co2_ppm", "humidity"]].head(10))
else:
    print(df.head(3))

print(df[(df["fruit"] == "Banana")]["label"].value_counts())
print(df[(df["fruit"] == "Banana") & (df["label"] == "BAD")][["co2_ppm", "humidity"]].describe())