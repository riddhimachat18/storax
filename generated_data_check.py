import pandas as pd

# Load the augmented dataset
df = pd.read_csv('storax_augmented.csv')

# Compute the groupby stats for shelf_life_days
stats = df.groupby("fruit")["shelf_life_days"].describe().round(2)

print("── shelf_life_days stats ──")
print(stats)

# Expected ranges (in days)
expected_ranges = {
    'Orange': (50, 56),
    'Pineapple': (25, 28),
    'Tomato': (10, 14),
    'Banana': (10, 14)
}

# Check if means are within expected ranges
issues = []
for fruit, (min_range, max_range) in expected_ranges.items():
    if fruit in stats.index:
        mean_val = stats.loc[fruit, 'mean']
        if not (min_range <= mean_val <= max_range):
            issues.append(f"{fruit}: mean {mean_val} is outside {min_range}-{max_range} days")

if issues:
    print("\n⚠️  Issues detected:")
    for issue in issues:
        print(f"  - {issue}")
    print("\nSuggestion: The temperature column may need unit checking (e.g., Celsius vs Fahrenheit).")
else:
    print("\n✓ All shelf life means are within expected ranges.")