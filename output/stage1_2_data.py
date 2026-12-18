"""
Stage 1: Data Preparation
Stage 2: Horizon Framing (H1 = early, H2 = late)
"""
import pandas as pd
import numpy as np
import json

RAW_PATH = "Data/data.csv"
OUT_DIR = "output"

df = pd.read_csv(RAW_PATH, sep=";")
df.columns = [c.strip().replace("\t", "") for c in df.columns]

# Binary relabel: Dropout = 1, {Graduate, Enrolled} = 0
df["Y"] = (df["Target"] == "Dropout").astype(int)
df = df.drop(columns=["Target"])

print("Total records:", len(df))
print("Positive (dropout) rate:", round(df["Y"].mean(), 4))
print("Missing values:", df.isnull().sum().sum())

# ---- Horizon feature sets ----
SEM2_COLS = [c for c in df.columns if "2nd sem" in c]
SEM1_COLS = [c for c in df.columns if "1st sem" in c]

# H1 (early / long horizon): demographics + admission + 1st-semester only
H1_FEATURES = [c for c in df.columns if c not in SEM2_COLS + ["Y"]]
# H2 (late / short horizon): everything including 2nd-semester
H2_FEATURES = [c for c in df.columns if c != "Y"]

print("\nH1 (early horizon) feature count:", len(H1_FEATURES))
print("H2 (late horizon) feature count:", len(H2_FEATURES))
print("2nd-semester features excluded from H1:", SEM2_COLS)

df.to_csv(f"{OUT_DIR}/clean_data.csv", index=False)
with open(f"{OUT_DIR}/horizon_features.json", "w") as f:
    json.dump({"H1": H1_FEATURES, "H2": H2_FEATURES}, f, indent=2)

print("\nSaved clean_data.csv and horizon_features.json")
