"""
Stage 5: Post-hoc Calibration
Winning model = CatBoost, Horizon H2, no resampling (baseline).
Splits held-out test into calibration-fit / final-eval halves (Kwon protocol),
applies Platt scaling (logistic) and isotonic regression, reports Brier score
before/after and plots a reliability diagram.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
from catboost import CatBoostClassifier
import pickle
import warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
RANDOM_STATE = 42

df = pd.read_csv(f"{OUT_DIR}/clean_data.csv")
with open(f"{OUT_DIR}/horizon_features.json") as f:
    horizons = json.load(f)

WINNING_HORIZON = "H2"
WINNING_TAU = 0.43  # from stage 4 CatBoost baseline result

feats = horizons[WINNING_HORIZON]
X = df[feats].values
y = df["Y"].values

# 60/20/20 split matching stage 4 scenario B
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# Split the held-out test set into calibration-fit half and final-eval half
X_calib_s, X_eval_s, y_calib, y_eval = train_test_split(
    X_test_s, y_test, test_size=0.5, stratify=y_test, random_state=RANDOM_STATE)

# Train final CatBoost on 60% training split (baseline, no resampling)
model = CatBoostClassifier(iterations=200, depth=6, random_state=RANDOM_STATE,
                            verbose=0, thread_count=2)
model.fit(X_train_s, y_train)

raw_calib_prob = model.predict_proba(X_calib_s)[:, 1]
raw_eval_prob = model.predict_proba(X_eval_s)[:, 1]

brier_raw = brier_score_loss(y_eval, raw_eval_prob)

# --- Platt scaling (logistic regression on raw scores) ---
platt = LogisticRegression()
platt.fit(raw_calib_prob.reshape(-1, 1), y_calib)
platt_eval_prob = platt.predict_proba(raw_eval_prob.reshape(-1, 1))[:, 1]
brier_platt = brier_score_loss(y_eval, platt_eval_prob)

# --- Isotonic regression ---
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(raw_calib_prob, y_calib)
iso_eval_prob = iso.predict(raw_eval_prob)
brier_iso = brier_score_loss(y_eval, iso_eval_prob)

print(f"Brier score - Raw (uncalibrated):  {brier_raw:.4f}")
print(f"Brier score - Platt scaling:        {brier_platt:.4f}")
print(f"Brier score - Isotonic regression:  {brier_iso:.4f}")

# --- Reliability diagram ---
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, (probs, title) in zip(
    axes,
    [(raw_eval_prob, f"Before calibration (Brier={brier_raw:.4f})"),
     (platt_eval_prob, f"After Platt scaling (Brier={brier_platt:.4f})")]
):
    frac_pos, mean_pred = calibration_curve(y_eval, probs, n_bins=10, strategy="uniform")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", color="#0F6E56", label="CatBoost (H2, baseline)")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/stage5_calibration_curves.png", dpi=150)
print("\nSaved stage5_calibration_curves.png")

# Save calibration results + artifacts for SHAP stage
calib_results = {
    "winning_model": "CatBoost", "winning_horizon": WINNING_HORIZON,
    "brier_raw": brier_raw, "brier_platt": brier_platt, "brier_isotonic": brier_iso,
}
with open(f"{OUT_DIR}/stage5_calibration_results.json", "w") as f:
    json.dump(calib_results, f, indent=2)

artifacts = {
    "model": model, "scaler": scaler, "platt": platt, "iso": iso,
    "X_train_s": X_train_s, "y_train": y_train,
    "X_eval_s": X_eval_s, "y_eval": y_eval,
    "X_test_s": X_test_s, "y_test": y_test,
    "features": feats, "threshold": WINNING_TAU,
}
with open(f"{OUT_DIR}/stage5_artifacts.pkl", "wb") as f:
    pickle.dump(artifacts, f)
print("Saved stage5_artifacts.pkl and stage5_calibration_results.json")
