"""Profile the HR dataset before modelling. Takes the csv path as an arg."""
import sys

import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, encoding="utf-8-sig")

print(f"shape: {df.shape}")
print(f"duplicate rows: {df.duplicated().sum()}")
print(f"total nulls: {int(df.isna().sum().sum())}")

print("\n--- target ---")
print(df["Attrition"].value_counts())
print(df["Attrition"].value_counts(normalize=True).round(4))

const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
print(f"\n--- constant columns (no signal) ---\n{const}")

ids = [c for c in df.columns
       if df[c].nunique() == len(df) and c != "Attrition"]
print(f"\n--- id-like columns (leak / no signal) ---\n{ids}")

num = df.select_dtypes(include="number").columns.tolist()
cat = [c for c in df.columns if c not in num]
print(f"\n--- {len(cat)} object columns ---")
for c in cat:
    print(f"  {c:26s} {df[c].nunique():3d}  {sorted(df[c].unique())[:6]}")

print(f"\n--- {len(num)} numeric columns ---")
desc = df[num].describe().T[["min", "mean", "max"]].round(1)
print(desc.to_string())
