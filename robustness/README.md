# Robustness and Supplementary Analyses

Scripts for additional analyses that support the main findings. All scripts read from `neuro_crash_features.xlsx` (in `data/`) and/or pre-computed pipeline output CSVs (in `output/`).

## Scripts

| Script | Purpose | Runtime | Data needed |
|--------|---------|---------|-------------|
| `temporal_subgroup.py` | Splits crashes into recent vs distant subgroups; tests temporal stability of brain-crash signal | ~10 min | xlsx |
| `kfold_cv.py` | 10x5-fold stratified CV (no replacement) vs bootstrap comparison; addresses bootstrap optimism concern | ~15 min | xlsx |
| `leave_one_age_out.py` | Train on 3 age groups, test on held-out 4th; tests cross-age-group generalisation | ~10 min | xlsx |
| `model_comparison.py` | Formal RF vs logistic regression (Models A/B/C) comparison table | <1 min | CSVs |
| `shap_residualised.py` | Re-run SHAP on TotalGM-residualised volumes; isolates region-specific effects | ~20 min | xlsx |
| `recalibration.py` | Post-hoc recalibration (Platt scaling + isotonic regression); improves Brier scores | ~10 min | xlsx |
| `feature_importance_age.py` | Jaccard overlap + Spearman rank correlation of SHAP rankings across age groups | <1 min | CSVs |

## Running

```bash
# Quick analyses (read from existing CSVs only)
python robustness/model_comparison.py
python robustness/feature_importance_age.py

# ML-based analyses (require xlsx data file, longer runtime)
python robustness/recalibration.py
python robustness/kfold_cv.py
python robustness/leave_one_age_out.py
python robustness/shap_residualised.py
python robustness/temporal_subgroup.py
```

## Pipeline Consistency

All ML scripts follow the main pipeline conventions:
- **Seeds:** `42 + i` for each bootstrap/fold iteration
- **Train/test split:** 70/30 stratified
- **SMOTE:** `k_neighbors = min(5, minority_count - 1)`
- **RF defaults:** `n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight='balanced'`
- **Imputation:** median; **Scaling:** StandardScaler (fit on train only)

## Notes

- **temporal_subgroup.py:** The current dataset has only binary crash indicators without temporal metadata. If no temporal column exists, the script runs crash-type-specific analysis as a proxy and saves a report explaining the limitation.
- **shap_residualised.py:** Requires the `shap` package. Residualisation removes the linear TotalGM effect before SHAP computation.
- **recalibration.py:** Uses 3-way split (60% train / 15% calibrate / 25% test) to avoid information leakage.
