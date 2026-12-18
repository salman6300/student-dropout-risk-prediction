"""
Stage 3: Base Modeling
Trains 6 classifiers (SVM, MLP, LightGBM, XGBoost, CatBoost, Stacking) per horizon,
tunes via small grid + 5-fold CV, evaluates at default 0.5 threshold AND
F1-optimized threshold (swept on CV out-of-fold predictions).
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                              matthews_corrcoef, precision_score, recall_score)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
RANDOM_STATE = 42

df = pd.read_csv(f"{OUT_DIR}/clean_data.csv")
with open(f"{OUT_DIR}/horizon_features.json") as f:
    horizons = json.load(f)

CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)


def best_threshold(y_true, y_prob):
    """Sweep threshold 0..1, return the one maximizing F1."""
    thresholds = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    best_t = thresholds[int(np.argmax(f1s))]
    return best_t


def evaluate(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AP": average_precision_score(y_true, y_prob),
        "AUC": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def get_models():
    """Return dict of name -> (estimator, small param grid)."""
    models = {
        "SVM": (SVC(probability=True, random_state=RANDOM_STATE, cache_size=500),
                {"C": [10], "gamma": ["scale"]}),
        "MLP": (MLPClassifier(max_iter=300, random_state=RANDOM_STATE, early_stopping=True),
                {"hidden_layer_sizes": [(20,)]}),
        "LightGBM": (LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1, n_jobs=1),
                     {"n_estimators": [150], "max_depth": [4, 6]}),
        "XGBoost": (XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1),
                    {"n_estimators": [150], "max_depth": [4, 6]}),
        "CatBoost": (CatBoostClassifier(random_state=RANDOM_STATE, verbose=0, thread_count=2),
                     {"iterations": [200], "depth": [6]}),
    }
    return models


def run_horizon(horizon_name, feature_list, df):
    print(f"\n{'='*60}\nHORIZON: {horizon_name}  ({len(feature_list)} features)\n{'='*60}")

    X = df[feature_list].values
    y = df["Y"].values

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = get_models()
    results = {}
    fitted = {}

    for name, (estimator, grid) in models.items():
        print(f"  Tuning {name}...")
        gs = GridSearchCV(estimator, grid, scoring="average_precision", cv=CV, n_jobs=2)
        gs.fit(X_train_s, y_train)
        best_model = gs.best_estimator_
        fitted[name] = best_model

        # CV out-of-fold probs on training set -> pick threshold
        oof_prob = cross_val_predict(best_model, X_train_s, y_train, cv=CV,
                                      method="predict_proba", n_jobs=2)[:, 1]
        tau = best_threshold(y_train, oof_prob)

        # Test set evaluation
        test_prob = best_model.predict_proba(X_test_s)[:, 1]
        metrics_default = evaluate(y_test, test_prob, 0.5)
        metrics_opt = evaluate(y_test, test_prob, tau)

        results[name] = {
            "best_params": gs.best_params_,
            "threshold_opt": round(float(tau), 3),
            "default": metrics_default,
            "optimized": metrics_opt,
        }
        print(f"    {name}: AP={metrics_default['AP']:.3f}  "
              f"F1(0.5)={metrics_default['F1']:.3f}  F1(opt={tau:.2f})={metrics_opt['F1']:.3f}  "
              f"MCC(opt)={metrics_opt['MCC']:.3f}")

    # Stacking ensemble (logistic regression meta-learner)
    print("  Tuning Stacking...")
    estimators = [(n, fitted[n]) for n in ["SVM", "MLP", "LightGBM", "XGBoost", "CatBoost"]]
    stack = StackingClassifier(estimators=estimators,
                                final_estimator=LogisticRegression(max_iter=1000),
                                cv=3, n_jobs=2, passthrough=False)
    stack.fit(X_train_s, y_train)
    oof_prob = cross_val_predict(stack, X_train_s, y_train, cv=CV,
                                  method="predict_proba", n_jobs=1)[:, 1]
    tau = best_threshold(y_train, oof_prob)
    test_prob = stack.predict_proba(X_test_s)[:, 1]
    metrics_default = evaluate(y_test, test_prob, 0.5)
    metrics_opt = evaluate(y_test, test_prob, tau)
    results["Stacking"] = {
        "best_params": {},
        "threshold_opt": round(float(tau), 3),
        "default": metrics_default,
        "optimized": metrics_opt,
    }
    print(f"    Stacking: AP={metrics_default['AP']:.3f}  "
          f"F1(0.5)={metrics_default['F1']:.3f}  F1(opt={tau:.2f})={metrics_opt['F1']:.3f}  "
          f"MCC(opt)={metrics_opt['MCC']:.3f}")

    return results, fitted, scaler, (X_train, X_test, y_train, y_test)


all_results = {}
saved_artifacts = {}

for hname, feats in horizons.items():
    res, fitted, scaler, split = run_horizon(hname, feats, df)
    all_results[hname] = res
    saved_artifacts[hname] = {"fitted": fitted, "scaler": scaler, "split": split, "features": feats}

# Save results table
rows = []
for hname, res in all_results.items():
    for model_name, m in res.items():
        rows.append({
            "Horizon": hname, "Classifier": model_name,
            "AP": m["default"]["AP"], "AUC": m["default"]["AUC"],
            "F1_default": m["default"]["F1"], "MCC_default": m["default"]["MCC"],
            "Threshold_opt": m["threshold_opt"],
            "F1_opt": m["optimized"]["F1"], "MCC_opt": m["optimized"]["MCC"],
            "Precision_opt": m["optimized"]["Precision"], "Recall_opt": m["optimized"]["Recall"],
        })
results_df = pd.DataFrame(rows)
results_df.to_csv(f"{OUT_DIR}/stage3_base_modeling_results.csv", index=False)
print("\n\nSaved stage3_base_modeling_results.csv")
print(results_df.round(3).to_string(index=False))

import pickle
with open(f"{OUT_DIR}/stage3_artifacts.pkl", "wb") as f:
    pickle.dump(saved_artifacts, f)
print("\nSaved stage3_artifacts.pkl")
