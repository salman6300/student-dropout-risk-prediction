"""
Stage 6: SHAP-based Explainability
Global summary plot + one local (single-student) explanation example
for the final calibrated CatBoost model (H2, baseline).
"""
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"

with open(f"{OUT_DIR}/stage5_artifacts.pkl", "rb") as f:
    art = pickle.load(f)

model = art["model"]
feats = art["features"]
X_eval_s = art["X_eval_s"]
y_eval = art["y_eval"]
iso = art["iso"]
threshold = art["threshold"]

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_eval_s)

# --- Global summary plot ---
plt.figure(figsize=(9, 7))
shap.summary_plot(shap_values, X_eval_s, feature_names=feats, show=False, max_display=10)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/stage6_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved stage6_shap_summary.png")

# --- Feature importance ranking (mean |SHAP|) ---
mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({"feature": feats, "mean_abs_shap": mean_abs_shap})
importance_df = importance_df.sort_values("mean_abs_shap", ascending=False)
importance_df.to_csv(f"{OUT_DIR}/stage6_feature_importance.csv", index=False)
print("\nTop 10 features by mean |SHAP value|:")
print(importance_df.head(10).to_string(index=False))

# --- Local explanation example: pick one high-risk and one low-risk student ---
raw_probs = model.predict_proba(X_eval_s)[:, 1]
calibrated_probs = iso.predict(raw_probs)

high_idx = int(np.argmax(calibrated_probs))
low_idx = int(np.argmin(calibrated_probs))

def explain_student(idx, label):
    print(f"\n--- {label} (row {idx}) ---")
    print(f"Calibrated dropout risk: {calibrated_probs[idx]:.3f}  "
          f"(Alert={'YES' if calibrated_probs[idx] >= threshold else 'NO'}, threshold={threshold})")
    contribs = pd.Series(shap_values[idx], index=feats).sort_values(key=abs, ascending=False)
    print("Top 5 SHAP drivers:")
    for feat, val in contribs.head(5).items():
        direction = "increases" if val > 0 else "decreases"
        print(f"  {feat:45s}  SHAP={val:+.3f}  ({direction} risk)")
    return {
        "row": idx, "risk": float(calibrated_probs[idx]),
        "alert": bool(calibrated_probs[idx] >= threshold),
        "top_drivers": [{"feature": f, "shap": float(v)} for f, v in contribs.head(5).items()],
    }

high_example = explain_student(high_idx, "HIGH-RISK STUDENT")
low_example = explain_student(low_idx, "LOW-RISK STUDENT")

with open(f"{OUT_DIR}/stage6_local_explanations.json", "w") as f:
    json.dump({"high_risk_example": high_example, "low_risk_example": low_example}, f, indent=2)
print("\nSaved stage6_local_explanations.json")

# --- Dependence plot for top feature ---
top_feature_idx = feats.index(importance_df.iloc[0]["feature"])
plt.figure(figsize=(7, 5))
shap.dependence_plot(top_feature_idx, shap_values, X_eval_s, feature_names=feats, show=False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/stage6_shap_dependence_top.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved stage6_shap_dependence_top.png")
