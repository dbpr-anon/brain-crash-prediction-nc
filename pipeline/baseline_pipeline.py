# -*- coding: utf-8 -*-
"""
Baseline Demographics-Only Model for Crash Risk Prediction
============================================================
Purpose
-------
This script provides an incremental-validity baseline: it trains logistic
regression models using ONLY the three demographic variables
(Age, Sex, AvgDriveKM) — no grey-matter features — so that the added
predictive value of neuroimaging can be quantified.

The ROC-AUC and PR-AUC from this script should be compared directly
with Table 2 of the main manuscript (which uses the full RF + RFECV
pipeline with all 103 features).

Methodology mirrors the main pipeline:
  - Same age-group × crash-type grid (35 cells + pooled)
  - Same 20 bootstrap iterations with identical seeds (42 + i)
  - Same 70/30 stratified train/test split
  - Same SMOTE class-balancing on training set only
  - Logistic regression (no RFECV needed — only 3 features)
  - Same performance metrics (ROC-AUC, PR-AUC, F1, Accuracy, Precision, Recall)

This file is part of the code-availability-nc supplementary analysis set.
Data file is expected at ../data/neuro_crash_features.xlsx (relative to this
script), or specify with --data.

Usage
-----
    python baseline_pipeline.py [--data PATH] [--output PATH]
                                [--bootstraps N]
                                [--demo-cols Age Sex AvgDriveKM]

Prerequisites
-------------
    pip install scikit-learn imbalanced-learn openpyxl pandas numpy

Output
------
    <output>/Table_Baseline_Demographics.csv / .xlsx
    <output>/Table_Baseline_Demographics_AllCrash.csv  (All.Tct only, formatted like Table 2)
"""

import os
import sys
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc
)
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# ============================================================
# ARGUMENT PARSING
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def parse_args():
    parser = argparse.ArgumentParser(
        description="Baseline demographics-only model for incremental-validity comparison"
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to input Excel file (default: ../data/neuro_crash_features.xlsx)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output directory (default: output/<timestamp>/baseline/ in script dir)'
    )
    parser.add_argument(
        '--bootstraps', type=int, default=20,
        help='Number of bootstrap iterations (default: 20)'
    )
    parser.add_argument(
        '--demo-cols', nargs='+',
        default=['Age', 'Sex', 'AvgDriveKM'],
        help='Demographic predictor columns to use (default: Age Sex AvgDriveKM)'
    )
    return parser.parse_args()


# ============================================================
# CONFIGURATION
# ============================================================

args         = parse_args()
DEMO_COLS    = args.demo_cols
N_BOOTSTRAPS = args.bootstraps

# Default data: neuro_crash_features.xlsx in the same directory as this script.
# Copy the file here so no --data argument is needed.
DATA_FILE = args.data or os.path.join(SCRIPT_DIR, "..", "data", "neuro_crash_features.xlsx")

_stamp = datetime.now().strftime("%Y%m%d_%H%M")
OUT_DIR = args.output or os.path.join(SCRIPT_DIR, "output", _stamp, "baseline")
os.makedirs(OUT_DIR, exist_ok=True)

AGE_COMBINATIONS = [(30, 40), (40, 50), (50, 60), (60, 70), (30, 70)]
AGE_LABELS = {
    '30-40': '30-39', '40-50': '40-49',
    '50-60': '50-59', '60-70': '60-69', '30-70': '30-69',
}
CRASH_LABELS = {
    'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
    'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}


# ============================================================
# LOAD DATA
# ============================================================

print(f"Loading data: {DATA_FILE}")
if not os.path.isfile(DATA_FILE):
    print(f"[ERROR] Data file not found: {DATA_FILE}")
    print("  Use --data PATH to specify the correct location.")
    sys.exit(1)

datas = pd.read_excel(DATA_FILE)
if 'ID' in datas.columns:
    datas['SubjectID'] = datas['ID'].astype(str)
else:
    datas['SubjectID'] = datas.index.astype(str)

accident_columns   = [c for c in datas.columns if c.startswith('Accident')]
exclude_columns    = {'Accident16', 'Accident17'}
selected_accidents = [c for c in accident_columns if c not in exclude_columns]

# Verify demographic columns exist
missing_demo = [c for c in DEMO_COLS if c not in datas.columns]
if missing_demo:
    print(f"[ERROR] These demographic columns were not found: {missing_demo}")
    print(f"  Available columns: {list(datas.columns)}")
    sys.exit(1)

print(f"  Participants:   {len(datas):,}")
print(f"  Crash columns:  {len(selected_accidents)}")
print(f"  Demographic predictors: {DEMO_COLS}")
print(f"  Bootstraps:     {N_BOOTSTRAPS}")
print(f"  Output:         {OUT_DIR}")
print("=" * 70)


# ============================================================
# MAIN LOOP
# ============================================================

results = []
total   = len(AGE_COMBINATIONS) * len(selected_accidents) * N_BOOTSTRAPS
counter = 0

for (min_age, max_age) in AGE_COMBINATIONS:
    agegrp   = f"{min_age}-{max_age}"
    age_data = datas[(datas['Age'] >= min_age) & (datas['Age'] < max_age)].copy()

    for accident_type in selected_accidents:
        X_full = age_data[DEMO_COLS].to_numpy(dtype=float, copy=True)
        y_full = age_data[accident_type].astype(int).to_numpy(dtype=int, copy=True)

        boot_roc, boot_pr, boot_f1   = [], [], []
        boot_acc, boot_prec, boot_rec = [], [], []
        n_success = 0

        for boot_i in range(N_BOOTSTRAPS):
            counter += 1
            if counter % 50 == 0:
                print(f"  [{counter}/{total}] {agegrp} | {accident_type} | boot={boot_i}")

            seed = 42 + boot_i

            # Bootstrap resample
            X_boot, y_boot = resample(
                X_full, y_full,
                n_samples=len(y_full), random_state=seed
            )

            class_counts = np.bincount(y_boot.astype(int))
            if len(class_counts) < 2 or np.min(class_counts) < 2:
                continue

            # Stratified 70/30 split
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_boot, y_boot,
                    test_size=0.30, stratify=y_boot, random_state=seed
                )
            except ValueError:
                continue

            if len(np.unique(y_test)) < 2:
                continue

            # Impute + scale (fit on train only)
            imp = SimpleImputer(strategy='median').fit(X_train)
            X_train_imp = imp.transform(X_train)
            X_test_imp  = imp.transform(X_test)

            scaler = StandardScaler().fit(X_train_imp)
            X_train_sc = scaler.transform(X_train_imp)
            X_test_sc  = scaler.transform(X_test_imp)

            # SMOTE on training data only
            minority_count = int(np.min(np.bincount(y_train.astype(int))))
            if minority_count < 2:
                continue
            k_neighbors = min(5, minority_count - 1)

            try:
                sm = SMOTE(random_state=seed, k_neighbors=k_neighbors)
                X_tr_res, y_tr_res = sm.fit_resample(X_train_sc, y_train)
            except Exception:
                # If SMOTE fails (e.g., too few samples), use training data as-is
                X_tr_res, y_tr_res = X_train_sc, y_train

            # Logistic regression with class_weight='balanced' for additional imbalance handling
            try:
                clf = LogisticRegression(
                    max_iter=2000, solver='lbfgs',
                    class_weight='balanced', random_state=seed
                ).fit(X_tr_res, y_tr_res)
            except Exception:
                continue

            y_proba = clf.predict_proba(X_test_sc)[:, 1]
            y_pred  = clf.predict(X_test_sc)

            try:
                roc = roc_auc_score(y_test, y_proba)
            except Exception:
                roc = np.nan

            try:
                prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba)
                pr = auc(rec_c, prec_c)
            except Exception:
                pr = np.nan

            f1  = f1_score(y_test, y_pred, zero_division=0)
            acc = accuracy_score(y_test, y_pred)
            pre = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)

            boot_roc.append(roc)
            boot_pr.append(pr)
            boot_f1.append(f1)
            boot_acc.append(acc)
            boot_prec.append(pre)
            boot_rec.append(rec)
            n_success += 1

        if n_success == 0:
            results.append({
                'AgeGroup': agegrp, 'AgeLabel': AGE_LABELS.get(agegrp, agegrp),
                'Accident': accident_type,
                'CrashLabel': CRASH_LABELS.get(accident_type, accident_type),
                'N_success': 0,
                'ROC_AUC_mean': np.nan, 'ROC_AUC_sd': np.nan,
                'PR_AUC_mean':  np.nan, 'PR_AUC_sd':  np.nan,
                'F1_mean':      np.nan, 'F1_sd':      np.nan,
                'Acc_mean':     np.nan, 'Prec_mean':  np.nan, 'Rec_mean': np.nan,
            })
            continue

        def ms(arr): return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=1))

        roc_m, roc_s = ms(boot_roc)
        pr_m,  pr_s  = ms(boot_pr)
        f1_m,  f1_s  = ms(boot_f1)
        acc_m, _     = ms(boot_acc)
        pre_m, _     = ms(boot_prec)
        rec_m, _     = ms(boot_rec)

        results.append({
            'AgeGroup':    agegrp,
            'AgeLabel':    AGE_LABELS.get(agegrp, agegrp),
            'Accident':    accident_type,
            'CrashLabel':  CRASH_LABELS.get(accident_type, accident_type),
            'N_success':   n_success,
            'ROC_AUC_mean': roc_m, 'ROC_AUC_sd': roc_s,
            'PR_AUC_mean':  pr_m,  'PR_AUC_sd':  pr_s,
            'F1_mean':      f1_m,  'F1_sd':       f1_s,
            'Acc_mean':     acc_m, 'Prec_mean':   pre_m, 'Rec_mean': rec_m,
        })

        print(f"  {agegrp} | {CRASH_LABELS.get(accident_type, accident_type)} | "
              f"n={n_success} | ROC-AUC={roc_m:.3f}+/-{roc_s:.3f} | "
              f"PR-AUC={pr_m:.3f}+/-{pr_s:.3f} | F1={f1_m:.3f}+/-{f1_s:.3f}")


# ============================================================
# OUTPUT
# ============================================================

df_out = pd.DataFrame(results)

# Format mean +/- sd columns as strings for display (like main Table 2)
def fmt(m, s, n=3): return f"{m:.{n}f}+/-{s:.{n}f}" if not np.isnan(m) else "-"

df_display = pd.DataFrame({
    'Age Group':   df_out['AgeLabel'],
    'Crash Type':  df_out['CrashLabel'],
    'N (boots)':   df_out['N_success'],
    'ROC-AUC':     [fmt(r, s) for r, s in zip(df_out['ROC_AUC_mean'], df_out['ROC_AUC_sd'])],
    'PR-AUC':      [fmt(r, s) for r, s in zip(df_out['PR_AUC_mean'],  df_out['PR_AUC_sd'])],
    'F1-Score':    [fmt(r, s) for r, s in zip(df_out['F1_mean'],       df_out['F1_sd'])],
    'Accuracy':    df_out['Acc_mean'].round(3),
    'Precision':   df_out['Prec_mean'].round(3),
    'Recall':      df_out['Rec_mean'].round(3),
})

csv_path  = os.path.join(OUT_DIR, "Table_Baseline_Demographics.csv")
xlsx_path = os.path.join(OUT_DIR, "Table_Baseline_Demographics.xlsx")
raw_path  = os.path.join(OUT_DIR, "Table_Baseline_Demographics_raw.csv")

df_display.to_csv(csv_path, index=False, encoding='utf-8-sig')
df_out.to_csv(raw_path, index=False, encoding='utf-8-sig')

try:
    df_display.to_excel(xlsx_path, index=False)
    print(f"\nSaved: {xlsx_path}")
except Exception as e:
    print(f"[WARN] Excel export failed: {e}")

# All.Tct summary (formatted to match Table 2 of main manuscript)
df_alltct = df_out[df_out['Accident'] == 'AccidentAll'].copy()
print("\n" + "=" * 70)
print("DEMOGRAPHICS-ONLY BASELINE -- All.Tct (Combined Crash Risk)")
print("Compare with Table 2 of main manuscript (RF + RFECV + all features)")
print("=" * 70)
print(f"{'Age Group':<12} {'ROC-AUC':<16} {'PR-AUC':<16} {'F1':<14} {'N'}")
print("-" * 70)
for _, row in df_alltct.iterrows():
    if row['N_success'] == 0:
        continue
    label = AGE_LABELS.get(row['AgeGroup'], row['AgeGroup'])
    print(f"{label:<12} "
          f"{fmt(row['ROC_AUC_mean'], row['ROC_AUC_sd']):<16} "
          f"{fmt(row['PR_AUC_mean'],  row['PR_AUC_sd']):<16} "
          f"{fmt(row['F1_mean'],       row['F1_sd']):<14} "
          f"{int(row['N_success'])}")

alltct_path = os.path.join(OUT_DIR, "Table_Baseline_Demographics_AllCrash.csv")
df_alltct.to_csv(alltct_path, index=False, encoding='utf-8-sig')

print(f"\nAll results saved to: {OUT_DIR}")
print("Done.")
