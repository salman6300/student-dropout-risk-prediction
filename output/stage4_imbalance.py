"""
Stage 4: Class Imbalance Handling
Compares baseline vs SMOTE, ADASYN, ENN, Tomek-links, SMOTE-ENN
on the top 3 classifiers (CatBoost, XGBoost, LightGBM) for BOTH horizons,
using the two-scenario protocol from Kwon (2026):
  (a) no threshold opt: 80/20 split, resample train, eval at 0.5 on test
  (b) with threshold opt: 60/20/20 split, resample train, tune threshold on val, eval on test
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                              precision_score, recall_score)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from imblearn.combine import SMOTEENN
import warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
RANDOM_STATE = 42

df = pd.read_csv(f"{OUT_DIR}/clean_data.csv")
with open(f"{OUT_DIR}/horizon_features.json") as f:
    horizons = json.load(f)


def best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    return thresholds[int(np.argmax(f1s))]


def evaluate(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AP": average_precision_score(y_true, y_prob),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
    }


def get_classifier(name):
    if name == "CatBoost":
        return CatBoostClassifier(iterations=200, depth=6, random_state=RANDOM_STATE,
                                   verbose=0, thread_count=2)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=150, max_depth=6, random_state=RANDOM_STATE,
                              eval_metric="logloss", n_jobs=2)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=150, max_depth=6, random_state=RANDOM_STATE,
                               verbosity=-1, n_jobs=2)


RESAMPLERS = {
    "Baseline": None,
    "SMOTE": SMOTE(random_state=RANDOM_STATE),
    "ADASYN": ADASYN(random_state=RANDOM_STATE),
    "ENN": EditedNearestNeighbours(),
    "Tomek-links": TomekLinks(),
    "SMOTE-ENN": SMOTEENN(random_state=RANDOM_STATE),
}

CLASSIFIERS = ["CatBoost", "XGBoost", "LightGBM"]

all_rows = []

for hname, feats in horizons.items():
    print(f"\n{'='*60}\nHORIZON: {hname}\n{'='*60}")
    X = df[feats].values
    y = df["Y"].values

    # ---- Scenario A: no threshold optimization (80/20) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ---- Scenario B: with threshold optimization (60/20/20) ----
    X_tr2, X_temp, y_tr2, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test2, y_val, y_test2 = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE)
    scaler2 = StandardScaler()
    X_tr2_s = scaler2.fit_transform(X_tr2)
    X_val_s = scaler2.transform(X_val)
    X_test2_s = scaler2.transform(X_test2)

    for clf_name in CLASSIFIERS:
        for rs_name, resampler in RESAMPLERS.items():
            # --- Scenario A ---
            if resampler is None:
                Xr, yr = X_train_s, y_train
            else:
                Xr, yr = resampler.fit_resample(X_train_s, y_train)
            pos_rate = yr.mean()

            clf = get_classifier(clf_name)
            clf.fit(Xr, yr)
            prob_test = clf.predict_proba(X_test_s)[:, 1]
            m_default = evaluate(y_test, prob_test, 0.5)

            # --- Scenario B ---
            if resampler is None:
                Xr2, yr2 = X_tr2_s, y_tr2
            else:
                resampler_b = RESAMPLERS[rs_name].__class__(**resampler.get_params()) \
                    if rs_name != "Baseline" else None
                Xr2, yr2 = resampler_b.fit_resample(X_tr2_s, y_tr2)

            clf2 = get_classifier(clf_name)
            clf2.fit(Xr2, yr2)
            prob_val = clf2.predict_proba(X_val_s)[:, 1]
            tau = best_threshold(y_val, prob_val)
            prob_test2 = clf2.predict_proba(X_test2_s)[:, 1]
            m_opt = evaluate(y_test2, prob_test2, tau)

            row = {
                "Horizon": hname, "Classifier": clf_name, "Resampling": rs_name,
                "PosRate_train": round(pos_rate, 3),
                "AP": m_default["AP"], "F1_default": m_default["F1"], "MCC_default": m_default["MCC"],
                "Threshold_opt": round(float(tau), 3),
                "F1_opt": m_opt["F1"], "MCC_opt": m_opt["MCC"],
                "Precision_opt": m_opt["Precision"], "Recall_opt": m_opt["Recall"],
            }
            all_rows.append(row)
            print(f"  {clf_name:10s} {rs_name:12s} pos_rate={pos_rate:.2f}  "
                  f"AP={m_default['AP']:.3f}  F1(def)={m_default['F1']:.3f}  "
                  f"F1(opt)={m_opt['F1']:.3f}  MCC(opt)={m_opt['MCC']:.3f}")

results_df = pd.DataFrame(all_rows)
results_df.to_csv(f"{OUT_DIR}/stage4_imbalance_results.csv", index=False)
print("\n\nSaved stage4_imbalance_results.csv")
print(results_df.round(3).to_string(index=False))
