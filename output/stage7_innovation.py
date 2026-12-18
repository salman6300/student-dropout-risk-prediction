"""
Stage 7: INNOVATION
(A) Momentum / trajectory feature engineering — new signal not in the raw dataset.
(B) SHAP-Guided Targeted Oversampling — a custom resampler that concentrates
    synthetic diversity on the features SHAP identifies as most decision-relevant,
    instead of perturbing all features equally as vanilla SMOTE does.

Benchmarked against the existing baseline (CatBoost, H2, no resampling, F1=0.832,
MCC=0.756) established in Stages 3-4.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                              precision_score, recall_score)
from sklearn.neighbors import NearestNeighbors
from catboost import CatBoostClassifier
import shap
import warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
RANDOM_STATE = 42

df = pd.read_csv(f"{OUT_DIR}/clean_data.csv")
with open(f"{OUT_DIR}/horizon_features.json") as f:
    horizons = json.load(f)

H2_FEATURES = horizons["H2"]

# =====================================================================
# (A) MOMENTUM / TRAJECTORY FEATURE ENGINEERING
# =====================================================================
print("="*70)
print("PART A: Momentum / Trajectory Feature Engineering")
print("="*70)

df_eng = df.copy()

df_eng["delta_units_approved"] = (
    df_eng["Curricular units 2nd sem (approved)"] - df_eng["Curricular units 1st sem (approved)"]
)
df_eng["delta_grade"] = (
    df_eng["Curricular units 2nd sem (grade)"] - df_eng["Curricular units 1st sem (grade)"]
)
df_eng["approval_rate_1st"] = (
    df_eng["Curricular units 1st sem (approved)"] /
    df_eng["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
).fillna(0)
df_eng["approval_rate_2nd"] = (
    df_eng["Curricular units 2nd sem (approved)"] /
    df_eng["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)
).fillna(0)
df_eng["delta_approval_rate"] = df_eng["approval_rate_2nd"] - df_eng["approval_rate_1st"]

NEW_FEATURES = ["delta_units_approved", "delta_grade", "approval_rate_1st",
                 "approval_rate_2nd", "delta_approval_rate"]
H2_PLUS_FEATURES = H2_FEATURES + NEW_FEATURES

print(f"Added {len(NEW_FEATURES)} new momentum features: {NEW_FEATURES}")
print(f"H2 feature count: {len(H2_FEATURES)} -> H2+momentum: {len(H2_PLUS_FEATURES)}")

df_eng.to_csv(f"{OUT_DIR}/clean_data_engineered.csv", index=False)


def evaluate(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AP": average_precision_score(y_true, y_prob),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
    }


def best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    return thresholds[int(np.argmax(f1s))]


X = df_eng[H2_PLUS_FEATURES].values
y = df_eng["Y"].values

# 60/20/20 split (train / val-for-threshold / test) matching earlier protocol
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# --- Baseline with momentum features, no resampling ---
model_momentum = CatBoostClassifier(iterations=200, depth=6, random_state=RANDOM_STATE,
                                     verbose=0, thread_count=2)
model_momentum.fit(X_train_s, y_train)
val_prob = model_momentum.predict_proba(X_val_s)[:, 1]
tau_momentum = best_threshold(y_val, val_prob)
test_prob = model_momentum.predict_proba(X_test_s)[:, 1]
m_momentum = evaluate(y_test, test_prob, tau_momentum)

print(f"\nH2+Momentum, no resampling: AP={m_momentum['AP']:.3f}  "
      f"F1(opt={tau_momentum:.2f})={m_momentum['F1']:.3f}  MCC(opt)={m_momentum['MCC']:.3f}")
print(f"(Baseline reference — H2 plain, no engineered features: AP=0.905  F1=0.832  MCC=0.756)")

# =====================================================================
# (B) SHAP-GUIDED TARGETED OVERSAMPLING
# =====================================================================
print("\n" + "="*70)
print("PART B: SHAP-Guided Targeted Oversampling")
print("="*70)

# Step 1: pilot model to get SHAP importances (uses the momentum-feature model above)
explainer = shap.TreeExplainer(model_momentum)
shap_values_train = explainer.shap_values(X_train_s)
mean_abs_shap = np.abs(shap_values_train).mean(axis=0)

TOP_K = 8
top_k_idx = np.argsort(mean_abs_shap)[::-1][:TOP_K]
top_k_features = [H2_PLUS_FEATURES[i] for i in top_k_idx]
print(f"Top-{TOP_K} SHAP-important features selected for targeted interpolation:")
for f in top_k_features:
    print(f"  - {f}")


def shap_guided_oversample(X, y, top_k_idx, target_ratio=1.0, k_neighbors=5,
                            random_state=42):
    """
    Custom oversampler: for each minority-class sample, find its k nearest
    minority-class neighbors (in full feature space). Generate a synthetic
    sample by interpolating ONLY along the top-SHAP-importance feature
    dimensions (random ratio per feature); all other (low-SHAP) features are
    copied unchanged from the base sample. This concentrates synthetic
    diversity on the dimensions that actually drive the model's decisions,
    unlike vanilla SMOTE which interpolates uniformly across all features.
    """
    rng = np.random.RandomState(random_state)
    X_min = X[y == 1]
    n_min = len(X_min)
    n_maj = (y == 0).sum()
    n_to_generate = int(n_maj * target_ratio) - n_min
    if n_to_generate <= 0:
        return X, y

    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n_min)).fit(X_min)
    _, neighbor_idx = nn.kneighbors(X_min)

    synthetic = []
    for _ in range(n_to_generate):
        i = rng.randint(0, n_min)
        neighbors_i = neighbor_idx[i][1:]  # exclude self
        j = neighbors_i[rng.randint(0, len(neighbors_i))]
        x_base = X_min[i].copy()
        x_neighbor = X_min[j]
        # interpolate only on top-SHAP feature dimensions
        gap = rng.uniform(0, 1, size=len(top_k_idx))
        x_base[top_k_idx] = x_base[top_k_idx] + gap * (x_neighbor[top_k_idx] - x_base[top_k_idx])
        synthetic.append(x_base)

    X_syn = np.array(synthetic)
    y_syn = np.ones(len(X_syn))
    X_new = np.vstack([X, X_syn])
    y_new = np.concatenate([y, y_syn])
    return X_new, y_new


X_shap_resampled, y_shap_resampled = shap_guided_oversample(
    X_train_s, y_train, top_k_idx, target_ratio=1.0, k_neighbors=5, random_state=RANDOM_STATE)

print(f"\nTraining set size: {len(X_train_s)} -> after SHAP-guided oversampling: {len(X_shap_resampled)}")
print(f"Positive rate: {y_train.mean():.3f} -> {y_shap_resampled.mean():.3f}")

model_shap_os = CatBoostClassifier(iterations=200, depth=6, random_state=RANDOM_STATE,
                                    verbose=0, thread_count=2)
model_shap_os.fit(X_shap_resampled, y_shap_resampled)
val_prob2 = model_shap_os.predict_proba(X_val_s)[:, 1]
tau_shap_os = best_threshold(y_val, val_prob2)
test_prob2 = model_shap_os.predict_proba(X_test_s)[:, 1]
m_shap_os = evaluate(y_test, test_prob2, tau_shap_os)

print(f"\nH2+Momentum + SHAP-guided oversampling: AP={m_shap_os['AP']:.3f}  "
      f"F1(opt={tau_shap_os:.2f})={m_shap_os['F1']:.3f}  MCC(opt)={m_shap_os['MCC']:.3f}")

# --- Comparison: vanilla SMOTE on same feature set, for a fair apples-to-apples check ---
from imblearn.over_sampling import SMOTE
sm = SMOTE(random_state=RANDOM_STATE)
X_smote, y_smote = sm.fit_resample(X_train_s, y_train)
model_smote = CatBoostClassifier(iterations=200, depth=6, random_state=RANDOM_STATE,
                                  verbose=0, thread_count=2)
model_smote.fit(X_smote, y_smote)
val_prob3 = model_smote.predict_proba(X_val_s)[:, 1]
tau_smote = best_threshold(y_val, val_prob3)
test_prob3 = model_smote.predict_proba(X_test_s)[:, 1]
m_smote = evaluate(y_test, test_prob3, tau_smote)

print(f"\nH2+Momentum + vanilla SMOTE (for comparison): AP={m_smote['AP']:.3f}  "
      f"F1(opt={tau_smote:.2f})={m_smote['F1']:.3f}  MCC(opt)={m_smote['MCC']:.3f}")

# =====================================================================
# FINAL COMPARISON TABLE
# =====================================================================
print("\n" + "="*70)
print("FINAL COMPARISON")
print("="*70)

results = [
    {"Configuration": "Baseline (H2, no engineering, no resampling)",
     "AP": 0.905, "F1": 0.832, "MCC": 0.756, "Threshold": 0.43},
    {"Configuration": "H2 + Momentum features, no resampling",
     "AP": round(m_momentum["AP"], 3), "F1": round(m_momentum["F1"], 3),
     "MCC": round(m_momentum["MCC"], 3), "Threshold": round(float(tau_momentum), 2)},
    {"Configuration": "H2 + Momentum + vanilla SMOTE",
     "AP": round(m_smote["AP"], 3), "F1": round(m_smote["F1"], 3),
     "MCC": round(m_smote["MCC"], 3), "Threshold": round(float(tau_smote), 2)},
    {"Configuration": "H2 + Momentum + SHAP-guided oversampling (proposed)",
     "AP": round(m_shap_os["AP"], 3), "F1": round(m_shap_os["F1"], 3),
     "MCC": round(m_shap_os["MCC"], 3), "Threshold": round(float(tau_shap_os), 2)},
]
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv(f"{OUT_DIR}/stage7_innovation_results.csv", index=False)
print("\nSaved stage7_innovation_results.csv")
