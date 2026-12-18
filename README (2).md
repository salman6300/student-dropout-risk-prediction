# Calibrated, Imbalance-Aware ML Framework for Early and Interpretable Student Dropout Risk Prediction

> M.Tech Capstone Project (2025-2027 batch) | Alliance School of Advanced Computing, Alliance University, Bengaluru

An end-to-end, seven-stage machine learning pipeline that predicts student dropout **early**, handles **class imbalance** properly, and outputs **calibrated, SHAP-explainable** risk scores that academic advisors can trust and act on.

The project implements and validates the framework of [Kwon (2026), *IEEE Access*](https://doi.org/10.1109/ACCESS.2026.3666870) on the public UCI dataset, then extends it with two original contributions: **momentum/trajectory features** and **SHAP-guided targeted oversampling**.

---

## Key Results

| Configuration | AP | F1 | MCC |
|---|---|---|---|
| CatBoost baseline (H2, threshold-optimized, no resampling) | 0.905 | 0.832 | 0.756 |
| + Momentum features (best model) | **0.910** | **0.837** | **0.768** |
| + Momentum + vanilla SMOTE | 0.907 | 0.826 | 0.757 |
| + Momentum + SHAP-guided oversampling (proposed) | 0.907 | 0.835 | 0.760 |

- **Calibration:** isotonic regression gave the best Brier score (**0.0810**), against 0.0812 raw and 0.0833 with Platt scaling.
- **Decision threshold:** F1-optimized at 0.43.
- **Top SHAP drivers:** 2nd-semester approved units, tuition fees up to date, 1st-semester approved units.
- **Reproducibility:** results were independently reproduced on a second machine, matching to four decimal places on Brier score.

## Problem and Motivation

Existing dropout early-warning systems tend to fall short in three ways:

1. **Little lead time.** Many models only flag dropout when it is already imminent.
2. **Imbalance ignored.** Dropout is a minority class, so plain accuracy is misleading.
3. **Opaque scores.** Uncalibrated, unexplained probabilities are hard for advisors to trust or justify.

This project targets three of the four research gaps identified by Kwon (2026): limited prediction horizon, inadequate class-imbalance handling, and lack of calibrated interpretability. The fourth gap, the first-year/cohort restriction, is deliberately out of scope because it needs a multi-year longitudinal registry that is not publicly available.

## Original Contributions

### 1. Momentum / trajectory features
Five engineered features capture change between semesters rather than static snapshots:

- `delta_units_approved`, `delta_grade`
- `approval_rate_1st`, `approval_rate_2nd`, `delta_approval_rate`

This was the **single largest improvement of any intervention tested**, larger than any resampling technique.

### 2. SHAP-guided targeted oversampling
A SMOTE variant that uses SHAP values from a pilot model to pick the top-k (k=8) most decision-relevant features, then interpolates synthetic minority samples **only along those dimensions**, copying all other features unchanged. This closes the loop between explainability and imbalance handling. It consistently outperformed vanilla SMOTE on F1 and MCC.

## Pipeline

```
1. Data preparation     -> binary target (Dropout vs not)
2. Horizon framing      -> H1 (early, 30 features) / H2 (late, 36 features)
3. Base modeling        -> 6 classifiers + F1-optimized threshold
4. Imbalance handling   -> SMOTE, ADASYN, ENN, Tomek-links, SMOTE-ENN vs threshold tuning
5. Calibration          -> Platt scaling vs isotonic regression
6. Explainability       -> SHAP global and per-student explanations
7. Innovation           -> momentum features + SHAP-guided oversampling
```

**Classifiers:** SVM (RBF), MLP, LightGBM, XGBoost, CatBoost, and a Stacking ensemble (five base learners with a logistic-regression meta-learner).

**Horizons:** H1 uses demographic, socioeconomic, admission, and 1st-semester data only (longer lead time). H2 adds 2nd-semester data (shorter lead time). Every classifier scores higher on H2, confirming the accuracy vs. lead-time trade-off.

## Dataset

[UCI: Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

| Attribute | Value |
|---|---|
| Records / features | 4,424 / 36 |
| Missing values | None |
| Original target | Graduate / Dropout / Enrolled |
| Binary target | Dropout = 1, otherwise 0 |
| Dropout rate | 32.12% (1,421 records) |
| Splits | Stratified 80/20 (Stage 3), 60/20/20 (Stages 4-5) |

## Main Findings

- Prediction quality **degrades as lead time increases** (H1 < H2 for every classifier).
- For strong gradient-boosting learners, **threshold optimization alone is enough**. No resampling beat the baseline on H2.
- Where resampling helps at all, **undersampling (ENN) beats oversampling**.
- **CatBoost is nearly calibrated out of the box**, and isotonic regression gives a small further gain.
- All qualitative findings replicate Kwon (2026). The higher absolute scores here come from the milder class imbalance (32% vs 3-5%), not from a better model.

## Tech Stack

Python 3.10, scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn, SHAP, pandas, NumPy, Matplotlib

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

> **Windows tip:** if PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` for that session. If `python` is not found, use the `py` launcher.

Download the dataset from the UCI link above and place it in `data/`, then run the pipeline notebook or script.

> Update the folder names and run command below to match your repo.

```
.
├── data/          # UCI dataset
├── notebooks/     # Stage-wise experiments
├── src/           # Pipeline code
├── results/       # Tables, calibration plots, SHAP figures
├── requirements.txt
└── README.md
```

## Limitations

- Single academic year per student, so true longitudinal (Gap 2) coverage is not possible
- Milder class imbalance than typical institutional registries, which likely understates the benefit of resampling
- Trimmed hyperparameter grid (3-fold CV) for runtime, versus 5-fold in the base paper

## Future Work

- Recalibrate and generate SHAP explanations for the momentum-enhanced model
- Extend momentum features to multi-semester longitudinal registry data
- Validate SHAP-guided oversampling on a severely imbalanced dataset (3-5% positive rate)
- Multi-institution replication to test portability
- Fairness audits across demographic subgroups

## Reference

J. B. Kwon, "A Portable, Generalizable Machine Learning Framework for Long-Term Student Dropout Prediction," *IEEE Access*, vol. 14, pp. 30830-30843, 2026. DOI: 10.1109/ACCESS.2026.3666870

## Author

**Syed Salman**, M.Tech CSE (2025-2027), Alliance University, Bengaluru
Supervisor: Dr. Tina Babu, Associate Professor, Dept. of CSE

- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)
- Email: syedsalmanmtech27@gmail.com

## License

MIT License. See `LICENSE` for details.
