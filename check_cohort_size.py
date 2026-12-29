import pandas as pd

d = pd.read_csv("moduleA_cohort.csv.gz")
val_test = d[d["split"].isin(["validation", "test"])]

print(f"Total rows: {len(d)}")
print(f"Validation+Test rows: {len(val_test)}")
print(f"Validation only: {(d['split']=='validation').sum()}")
print(f"Test only: {(d['split']=='test').sum()}")

# Calculate time estimates
print("\n--- TIME ESTIMATES AT ~7.2 SEC/SAMPLE ON PHI ---")
samples = {
    "1,000 (sample with --limit)": 1000,
    "Full validation+test": len(val_test),
}
for name, count in samples.items():
    hours = (count * 7.2) / 3600
    days = hours / 24
    if days > 1:
        print(f"{name}: {count:,} samples → {days:.1f} days ({hours:.0f} hours)")
    else:
        print(f"{name}: {count:,} samples → {hours:.1f} hours")
