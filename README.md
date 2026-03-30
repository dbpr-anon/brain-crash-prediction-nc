# Brain Structure Predicts Traffic Crash Risk

Code and pre-computed results for:

> **Structural MRI predicts real-world traffic crash risk in 8,166 cognitively healthy adults**
>
> [Authors removed for double-blind peer review]
>
> *Nature Communications* (2026)

## Overview

This repository contains all analysis code for predicting traffic crash risk from structural MRI grey-matter volumes in 8,166 cognitively healthy Japanese adults (aged 30–69 years). The pipeline uses age-stratified Random Forest classification with RFECV feature selection, SMOTE for class imbalance, and TreeSHAP for model explainability, validated across 100 bootstrap iterations.

**Key results:**
- ROC-AUC 0.864–0.883 across age groups for combined crash risk
- PR-AUC 0.626–0.731 (monotonic decline with age)
- Universal protective signature: larger grey-matter volume predicts lower crash probability in all 100 brain regions
- Sex-stratified models show equivalent accuracy but distinct neural predictors (Jaccard overlap = 0.071)
- Leave-one-age-group-out cross-validation confirms age-specific predictive features (ROC-AUC 0.49–0.54)
- Post-hoc Platt scaling reduces Brier scores by 0.034–0.067

## Repository Structure

```
├── pipeline/                 # Core analysis pipelines
│   ├── main_pipeline.py      # RF + RFECV + TreeSHAP (100 bootstraps)
│   ├── sex_stratified_pipeline.py  # Sex-filtered version
│   ├── baseline_pipeline.py  # Demographics-only logistic regression
│   └── sensitivity_pipeline.py     # Global vs regional GM sensitivity
│
├── postprocessing/           # Aggregate and compare pipeline outputs
│   ├── run_all_postprocessing.py   # Master runner
│   ├── summary_tables.py    # Reformat output → manuscript CSVs
│   ├── sex_comparison.py    # Male vs female statistical tests
│   ├── prauc_stat_tests.py  # Within-sex PR-AUC comparisons
│   ├── shap_analysis.py     # Cross-sex SHAP overlap analysis
│   ├── combined_comparison.py      # Sex-stratified vs pooled
│   ├── calibration_all_ages.py     # Calibration extraction
│   └── extra_analyses.py    # Sex-specific crash prevalence
│
├── robustness/               # Supplementary robustness checks
│   ├── temporal_subgroup.py  # Temporal stability (not used; no temporal data)
│   ├── kfold_cv.py           # 10×5-fold CV comparison
│   ├── leave_one_age_out.py  # Cross-age generalisation (→ ST19)
│   ├── model_comparison.py   # RF vs logistic regression (→ ST10)
│   ├── shap_residualised.py  # TotalGM-residualised SHAP (→ ST21)
│   ├── recalibration.py      # Post-hoc Platt/isotonic (→ ST20)
│   └── feature_importance_age.py   # SHAP across age groups
│
├── figures/                  # Figure generation scripts
│   ├── generate_main_figures.py     # Figures 3–5
│   ├── generate_sex_figures.py      # SF5–SF7
│   ├── generate_calibration_dca.py  # Figures 4–5
│   └── generate_sensitivity_figure.py  # SF4
│
├── runners/                  # Convenience launchers
│   ├── run_parallel.py       # Run all pipelines in parallel
│   ├── run_all.bat           # Windows sequential
│   └── run_all.sh            # Unix sequential
│
├── output/                   # Pre-computed summary results
│   ├── summary_tables/       # 50 manuscript-ready CSVs
│   ├── postprocessed/        # Sex-stratified aggregations
│   ├── baseline/             # Demographics-only results
│   ├── sensitivity/          # Sensitivity analysis results
│   └── robustness/           # Robustness check outputs
│
└── data/                     # Data directory (see data/README.md)
```

## System Requirements

- **Python:** 3.9.13 (tested; 3.9+ should work)
- **OS:** Windows 10/11, Linux, or macOS
- **RAM:** 16 GB recommended (8 GB minimum)
- **Disk:** ~2 GB for full pipeline output (per sex group, excluding models)

## Installation

```bash
git clone https://github.com/dbpr-anon/brain-crash-prediction-nc.git
cd brain-crash-prediction-nc
pip install -r requirements.txt
```

### Dependencies

| Package | Tested version | Purpose |
|---------|---------------|---------|
| scikit-learn | 1.2.2 | ML algorithms, CV, metrics |
| imbalanced-learn | 0.10.1 | SMOTE implementation |
| shap | 0.42.1 | TreeSHAP explainability |
| pandas | 1.5.3 | Data manipulation |
| numpy | 1.24.3 | Numerical computation |
| scipy | 1.10.1 | Non-parametric tests |
| statsmodels | 0.13.5 | LOWESS calibration |
| matplotlib | 3.7.1 | Visualisation |
| openpyxl | 3.0.10 | Excel file reading |

## Data

The input data file (`neuro_crash_features.xlsx`) contains participant-level neuroimaging data and is available on request from the corresponding author. See `data/README.md` for details.

Place the data file at:
```
data/neuro_crash_features.xlsx
```

## Reproduction

### Step 1: Run the main pipeline (combined sample)

```bash
python pipeline/main_pipeline.py
```

This runs 100 bootstrap iterations across 35 age-group × crash-type combinations. Output is written to a timestamped directory.

**Expected runtime:** ~8–12 hours on a standard machine (Intel i7, 16 GB RAM).

### Step 2: Run sex-stratified pipelines

```bash
python pipeline/sex_stratified_pipeline.py --sex male
python pipeline/sex_stratified_pipeline.py --sex female
python pipeline/sex_stratified_pipeline.py           # combined (same as Step 1)
```

Or run all in parallel:
```bash
python runners/run_parallel.py
```

**Expected runtime:** ~8–12 hours per sex group.

### Step 3: Run baseline and sensitivity analyses

```bash
python pipeline/baseline_pipeline.py
python pipeline/sensitivity_pipeline.py
```

**Expected runtime:** ~30 minutes total.

### Step 4: Run postprocessing

```bash
python postprocessing/run_all_postprocessing.py
```

This generates manuscript-ready summary tables by aggregating pipeline output.

### Step 5: Run robustness checks

```bash
python robustness/model_comparison.py          # <1 min  → ST10
python robustness/feature_importance_age.py    # <1 min  → cross-age SHAP consistency
python robustness/recalibration.py             # ~10 min → ST20
python robustness/kfold_cv.py                  # ~15 min → k-fold comparison
python robustness/leave_one_age_out.py         # ~10 min → ST19
python robustness/shap_residualised.py         # ~20 min → ST21
```

### Step 6: Generate figures

```bash
python figures/generate_main_figures.py
python figures/generate_sex_figures.py
python figures/generate_calibration_dca.py
python figures/generate_sensitivity_figure.py
```

## Pre-computed Results

The `output/` directory contains pre-computed summary results from our 100-bootstrap analysis. These are the authoritative values reported in the manuscript. See `output/README.md` for a complete file index.

## Manuscript Table Mapping

| Manuscript item | Source script | Output file |
|----------------|--------------|-------------|
| Table 2 (overall performance) | `pipeline/main_pipeline.py` | `output/summary_tables/Combined_Overall_Performance.csv` |
| Table 3 (top 15 predictors) | `pipeline/main_pipeline.py` | `output/summary_tables/Combined_Top15_Predictors.csv` |
| Table 4 (SHAP by age) | `pipeline/main_pipeline.py` | `output/summary_tables/Combined_SHAP_ByAgeCrash.csv` |
| Table 5 (calibration) | `pipeline/main_pipeline.py` | `output/summary_tables/Combined_Calibration.csv` |
| Table 6 (DCA) | `pipeline/main_pipeline.py` | `output/summary_tables/Combined_DCA_Summary.csv` |
| ST10 (sensitivity) | `pipeline/sensitivity_pipeline.py` | `output/sensitivity/Sensitivity_IncrementalROC.csv` |
| ST11–12 (sex models) | `pipeline/sex_stratified_pipeline.py` | `output/summary_tables/Male_Overall_Performance.csv` etc. |
| ST19 (LOAO) | `robustness/leave_one_age_out.py` | `output/robustness/leave_one_age_out_results.csv` |
| ST20 (recalibration) | `robustness/recalibration.py` | `output/robustness/recalibration_results.csv` |
| ST21 (residualised SHAP) | `robustness/shap_residualised.py` | `output/robustness/shap_residualised_top15.csv` |

## Reproducibility

Each bootstrap iteration uses a deterministic seed (`42 + iteration_number`, where iteration = 0–99). This seed is propagated to:
- Bootstrap resampling (`sklearn.utils.resample`)
- Train/test split (`train_test_split`)
- RFECV inner 5-fold CV
- GridSearchCV inner 5-fold CV
- SMOTE (`random_state`)
- Random Forest (`random_state`)

Given the same data, Python version, and package versions, results should be numerically reproducible.

## Crash Type Abbreviations

| Code | Description |
|------|-------------|
| All.Tct | Combined crash risk (any crash type) |
| Tct.1 | Parking lot crashes |
| Tct.2 | Intersection crashes |
| Tct.3 | Rear-end crashes |
| Tct.4 | Post-parking crashes |
| Tct.5 | Wall/guardrail crashes |
| Tct.6 | Lane-change crashes |

## License

MIT License. See [LICENSE](LICENSE).

## Citation

[Citation details will be provided upon publication.]

## Contact

[Contact details removed for double-blind peer review.]
