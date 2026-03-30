# -*- coding: utf-8 -*-
"""
Global Grey-Matter Sensitivity Analysis
========================================
Purpose
-------
Addresses the reviewer concern that the uniformly protective SHAP direction
across all 100 grey-matter regions may reflect a global brain-integrity signal
(total grey-matter volume) rather than regionally specific contributions.

All 100 GM features are already ICV-normalised (regional volume / intracranial
volume) before input. Total GM is computed as the sum of these 100 normalised
regional volumes, representing the global proportion of ICV occupied by grey
matter.

Analyses
--------
1. INCREMENTAL ROC-AUC COMPARISON (logistic regression, per age × crash):
   Model A -- Demographics only: [Age, Sex, AvgDriveKM]
   Model B -- Demographics + TotalGM: [Age, Sex, AvgDriveKM, TotalGM]
   Model C -- Demographics + all 100 regional GM volumes:
             [Age, Sex, AvgDriveKM, GM_region_1 … GM_region_100]
   ΔA→B: value added by global GM (over demographics alone)
   ΔB→C: value added by regional specificity (over global GM + demographics)

2. PARTIAL SPEARMAN CORRELATION (per age × crash):
   For each of the 100 GM regions, compute partial Spearman correlation with
   crash outcome (0/1), controlling for Age, Sex, AvgDriveKM, and TotalGM.
   Compares against unadjusted correlation (TotalGM not controlled).
   Shows whether regional associations survive global GM control.

3. DIRECTION CONSISTENCY (All.Tct only):
   For each region, count how many age groups show negative partial correlation
   with crash (larger volume → lower risk) after controlling for TotalGM.
   A result of ≥3/4 across age groups confirms robust regional protective effect.

This file is part of the code-availability-nc supplementary analysis set.
Data file is expected at ../data/neuro_crash_features.xlsx (relative to this
script), or specify with --data.

Usage
-----
    python pipeline_sensitivity_gm.py [--data PATH] [--output PATH]
                                      [--demo-cols Age Sex AvgDriveKM]
                                      [--bootstraps N]
                                      [--crash AccidentAll]

Prerequisites
-------------
    pip install scikit-learn imbalanced-learn openpyxl pandas numpy scipy

Output
------
    <output>/Sensitivity_IncrementalROC.csv / .xlsx   -- Models A, B, C comparison
    <output>/Sensitivity_PartialCorr_AllTct.csv / .xlsx -- Partial correlation per region
    <output>/Sensitivity_DirectionConsistency.csv        -- Direction robustness summary
    <output>/Sensitivity_Summary.txt                     -- Human-readable summary
"""

import os
import sys
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Global GM sensitivity analysis for SHAP uniformity concern"
    )
    parser.add_argument('--data', type=str, default=None,
        help='Path to input Excel file (default: ../data/neuro_crash_features.xlsx)')
    parser.add_argument('--output', type=str, default=None,
        help='Output directory (default: output/<timestamp>/sensitivity/)')
    parser.add_argument('--demo-cols', nargs='+', default=['Age', 'Sex', 'AvgDriveKM'],
        help='Demographic predictor columns (default: Age Sex AvgDriveKM)')
    parser.add_argument('--bootstraps', type=int, default=20,
        help='Bootstrap iterations for incremental ROC analysis (default: 20)')
    parser.add_argument('--crash', type=str, default='AccidentAll',
        help='Primary crash type for partial correlation analysis (default: AccidentAll)')
    return parser.parse_args()


args         = parse_args()
DEMO_COLS    = args.demo_cols
N_BOOTSTRAPS = args.bootstraps
PRIMARY_CRASH = args.crash

# Default data: neuro_crash_features.xlsx in the same directory as this script.
# Copy the file here so no --data argument is needed.
DATA_FILE = args.data or os.path.join(SCRIPT_DIR, "..", "data", "neuro_crash_features.xlsx")

_stamp  = datetime.now().strftime("%Y%m%d_%H%M")
OUT_DIR = args.output or os.path.join(SCRIPT_DIR, "output", _stamp, "sensitivity")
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

# Identify GM columns = all non-accident, non-demographic, non-ID columns
non_feature_cols = set(accident_columns) | set(DEMO_COLS) | {'SubjectID', 'ID'}
gm_cols = [c for c in datas.columns
           if c not in non_feature_cols
           and not c.startswith('Accident')]

# Validate
missing_demo = [c for c in DEMO_COLS if c not in datas.columns]
if missing_demo:
    print(f"[ERROR] Demographic columns not found: {missing_demo}")
    sys.exit(1)

if len(gm_cols) == 0:
    print("[ERROR] No grey-matter columns detected. Check column names.")
    sys.exit(1)

print(f"  Participants:   {len(datas):,}")
print(f"  GM columns:     {len(gm_cols)}")
print(f"  Demo columns:   {DEMO_COLS}")
print(f"  Crash columns:  {len(selected_accidents)}")
print(f"  Bootstraps:     {N_BOOTSTRAPS}")
print(f"  Output:         {OUT_DIR}")
print("=" * 70)

# Compute TotalGM per participant (sum of ICV-normalised regional volumes)
# All GM values are already divided by ICV, so TotalGM is the total proportion
# of intracranial volume occupied by grey matter.
datas['TotalGM'] = datas[gm_cols].sum(axis=1)
print(f"TotalGM: mean={datas['TotalGM'].mean():.4f}, "
      f"sd={datas['TotalGM'].std():.4f}, "
      f"range=[{datas['TotalGM'].min():.4f}, {datas['TotalGM'].max():.4f}]")


# ============================================================
# HELPER: BOOTSTRAP ROC-AUC FOR A GIVEN FEATURE SET
# ============================================================

def bootstrap_roc(df_age, accident, feature_cols, n_boots, seed_base=42):
    """
    Run n_boots bootstrap iterations of logistic regression on feature_cols.
    Returns (mean_roc, sd_roc, mean_pr, sd_pr, n_success).
    """
    X_full = df_age[feature_cols].to_numpy(dtype=float)
    y_full = df_age[accident].astype(int).to_numpy(dtype=int)

    roc_list, pr_list = [], []
    n_success = 0

    for i in range(n_boots):
        seed = seed_base + i

        X_boot, y_boot = resample(X_full, y_full,
                                  n_samples=len(y_full), random_state=seed)

        class_counts = np.bincount(y_boot.astype(int))
        if len(class_counts) < 2 or np.min(class_counts) < 2:
            continue

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_boot, y_boot, test_size=0.30,
                stratify=y_boot, random_state=seed
            )
        except ValueError:
            continue

        if len(np.unique(y_test)) < 2:
            continue

        imp = SimpleImputer(strategy='median').fit(X_train)
        X_train_imp = imp.transform(X_train)
        X_test_imp  = imp.transform(X_test)

        scaler = StandardScaler().fit(X_train_imp)
        X_train_sc = scaler.transform(X_train_imp)
        X_test_sc  = scaler.transform(X_test_imp)

        minority_count = int(np.min(np.bincount(y_train.astype(int))))
        if minority_count < 2:
            continue
        k_neighbors = min(5, minority_count - 1)

        try:
            sm = SMOTE(random_state=seed, k_neighbors=k_neighbors)
            X_tr_res, y_tr_res = sm.fit_resample(X_train_sc, y_train)
        except Exception:
            X_tr_res, y_tr_res = X_train_sc, y_train

        try:
            clf = LogisticRegression(
                max_iter=2000, solver='lbfgs',
                class_weight='balanced', random_state=seed
            ).fit(X_tr_res, y_tr_res)
            y_proba = clf.predict_proba(X_test_sc)[:, 1]
            roc = roc_auc_score(y_test, y_proba)
            prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba)
            pr  = auc(rec_c, prec_c)
            roc_list.append(roc)
            pr_list.append(pr)
            n_success += 1
        except Exception:
            continue

    if n_success == 0:
        return np.nan, np.nan, np.nan, np.nan, 0

    return (float(np.nanmean(roc_list)), float(np.nanstd(roc_list, ddof=1)),
            float(np.nanmean(pr_list)),  float(np.nanstd(pr_list, ddof=1)),
            n_success)


# ============================================================
# ANALYSIS 1: INCREMENTAL ROC-AUC (Models A, B, C)
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS 1: Incremental ROC-AUC -- Demographics / +TotalGM / +All100RegionalGM")
print("=" * 70)

inc_results = []

for (min_age, max_age) in AGE_COMBINATIONS:
    agegrp   = f"{min_age}-{max_age}"
    age_data = datas[(datas['Age'] >= min_age) & (datas['Age'] < max_age)].copy()

    for accident_type in selected_accidents:
        crash_label = CRASH_LABELS.get(accident_type, accident_type)
        print(f"  {AGE_LABELS.get(agegrp, agegrp)} | {crash_label}", end="  ")

        # Model A: Demographics only
        roc_a, sd_a, pr_a, pr_sd_a, n_a = bootstrap_roc(
            age_data, accident_type, DEMO_COLS, N_BOOTSTRAPS)

        # Model B: Demographics + TotalGM
        roc_b, sd_b, pr_b, pr_sd_b, n_b = bootstrap_roc(
            age_data, accident_type, DEMO_COLS + ['TotalGM'], N_BOOTSTRAPS)

        # Model C: Demographics + all 100 regional GM volumes
        roc_c, sd_c, pr_c, pr_sd_c, n_c = bootstrap_roc(
            age_data, accident_type, DEMO_COLS + gm_cols, N_BOOTSTRAPS)

        delta_ab = roc_b - roc_a if not (np.isnan(roc_a) or np.isnan(roc_b)) else np.nan
        delta_bc = roc_c - roc_b if not (np.isnan(roc_b) or np.isnan(roc_c)) else np.nan

        print(f"A={roc_a:.3f}  B={roc_b:.3f} ({delta_ab:+.3f})  "
              f"C={roc_c:.3f} ({delta_bc:+.3f})")

        inc_results.append({
            'AgeGroup':   agegrp,
            'AgeLabel':   AGE_LABELS.get(agegrp, agegrp),
            'Accident':   accident_type,
            'CrashLabel': crash_label,
            # Model A (demographics only)
            'ModelA_ROC_mean': roc_a, 'ModelA_ROC_sd': sd_a,
            'ModelA_PR_mean':  pr_a,  'ModelA_PR_sd':  pr_sd_a,
            'ModelA_N':        n_a,
            # Model B (+ TotalGM)
            'ModelB_ROC_mean': roc_b, 'ModelB_ROC_sd': sd_b,
            'ModelB_PR_mean':  pr_b,  'ModelB_PR_sd':  pr_sd_b,
            'ModelB_N':        n_b,
            # Model C (+ 100 regional GM)
            'ModelC_ROC_mean': roc_c, 'ModelC_ROC_sd': sd_c,
            'ModelC_PR_mean':  pr_c,  'ModelC_PR_sd':  pr_sd_c,
            'ModelC_N':        n_c,
            # Increments
            'Delta_A_to_B_ROC': delta_ab,  # global GM added value over demographics
            'Delta_B_to_C_ROC': delta_bc,  # regional specificity over global GM
        })

df_inc = pd.DataFrame(inc_results)
df_inc.to_csv(os.path.join(OUT_DIR, "Sensitivity_IncrementalROC.csv"),
              index=False, encoding='utf-8-sig')
try:
    df_inc.to_excel(os.path.join(OUT_DIR, "Sensitivity_IncrementalROC.xlsx"), index=False)
except Exception:
    pass

print("\n[SAVED] Sensitivity_IncrementalROC.csv / .xlsx")


# ============================================================
# ANALYSIS 2: PARTIAL SPEARMAN CORRELATION -- primary crash type
# ============================================================

print("\n" + "=" * 70)
print(f"ANALYSIS 2: Partial Spearman Correlations (controlling for TotalGM)")
print(f"Primary crash: {PRIMARY_CRASH} | All age groups")
print("=" * 70)

partial_corr_results = []

for (min_age, max_age) in AGE_COMBINATIONS:
    agegrp   = f"{min_age}-{max_age}"
    age_data = datas[(datas['Age'] >= min_age) & (datas['Age'] < max_age)].copy()

    if PRIMARY_CRASH not in age_data.columns:
        print(f"  [SKIP] {agegrp}: crash column '{PRIMARY_CRASH}' not found")
        continue

    y = age_data[PRIMARY_CRASH].astype(int).values
    n_crash = y.sum()
    if n_crash < 5:
        print(f"  [SKIP] {agegrp}: only {n_crash} crash cases")
        continue

    # Residuals of TotalGM after removing demographic effects
    # (used for partial correlation controlling for demographics + TotalGM)
    controls_df = age_data[DEMO_COLS + ['TotalGM']].copy()
    controls_np = SimpleImputer(strategy='median').fit_transform(controls_df)
    controls_scaled = StandardScaler().fit_transform(controls_np)

    print(f"  {AGE_LABELS.get(agegrp, agegrp)}: n={len(y)}, crashes={n_crash}")

    region_rows = []
    for gm_col in gm_cols:
        x_raw = age_data[gm_col].fillna(age_data[gm_col].median()).values

        # Unadjusted Spearman correlation (region vs crash)
        r_raw, p_raw = stats.spearmanr(x_raw, y)

        # Partial Spearman correlation controlling for Age, Sex, AvgDriveKM, TotalGM:
        # Residualize both x and y on the control variables using linear regression
        lr_x = LinearRegression().fit(controls_scaled, x_raw)
        lr_y = LinearRegression().fit(controls_scaled, y.astype(float))
        resid_x = x_raw - lr_x.predict(controls_scaled)
        resid_y = y.astype(float) - lr_y.predict(controls_scaled)

        r_part, p_part = stats.spearmanr(resid_x, resid_y)

        region_rows.append({
            'AgeGroup':           agegrp,
            'AgeLabel':           AGE_LABELS.get(agegrp, agegrp),
            'Region':             gm_col,
            'Spearman_r_raw':     round(r_raw,   4),
            'p_raw':              round(p_raw,    4),
            'Spearman_r_partial': round(r_part,  4),  # controlling for Age+Sex+AvgDriveKM+TotalGM
            'p_partial':          round(p_part,   4),
            'Direction_raw':      'negative' if r_raw  < 0 else 'positive',
            'Direction_partial':  'negative' if r_part < 0 else 'positive',
            'Direction_preserved': r_raw < 0 and r_part < 0,  # both negative = regional effect survives
        })

    df_region = pd.DataFrame(region_rows)
    partial_corr_results.append(df_region)

    n_neg_raw    = (df_region['Spearman_r_raw']     < 0).sum()
    n_neg_partial = (df_region['Spearman_r_partial'] < 0).sum()
    n_total = len(df_region)
    print(f"    Negative direction (raw):     {n_neg_raw}/{n_total} regions")
    print(f"    Negative direction (partial): {n_neg_partial}/{n_total} regions "
          f"(controlling for TotalGM)")

if partial_corr_results:
    df_partial_all = pd.concat(partial_corr_results, ignore_index=True)
    df_partial_all.to_csv(
        os.path.join(OUT_DIR, "Sensitivity_PartialCorr_AllTct.csv"),
        index=False, encoding='utf-8-sig'
    )
    try:
        df_partial_all.to_excel(
            os.path.join(OUT_DIR, "Sensitivity_PartialCorr_AllTct.xlsx"), index=False
        )
    except Exception:
        pass
    print("\n[SAVED] Sensitivity_PartialCorr_AllTct.csv / .xlsx")

    # ============================================================
    # ANALYSIS 3: DIRECTION CONSISTENCY ACROSS AGE GROUPS
    # ============================================================

    print("\n" + "=" * 70)
    print("ANALYSIS 3: Direction consistency across age groups (partial correlations)")
    print("=" * 70)

    age_groups_analyzed = [ag for ag in df_partial_all['AgeGroup'].unique()
                           if ag != '30-70']  # exclude pooled

    direction_rows = []
    for gm_col in gm_cols:
        df_region = df_partial_all[df_partial_all['Region'] == gm_col]

        n_neg_partial = 0
        n_neg_raw = 0
        n_total_ag = 0

        for ag in age_groups_analyzed:
            row = df_region[df_region['AgeGroup'] == ag]
            if len(row) == 0:
                continue
            r_part = row['Spearman_r_partial'].values[0]
            r_raw  = row['Spearman_r_raw'].values[0]
            if r_part < 0:
                n_neg_partial += 1
            if r_raw < 0:
                n_neg_raw += 1
            n_total_ag += 1

        direction_rows.append({
            'Region':                gm_col,
            'N_age_groups':          n_total_ag,
            'N_negative_raw':        n_neg_raw,
            'N_negative_partial':    n_neg_partial,
            'Pct_negative_raw':      round(100 * n_neg_raw / n_total_ag, 1) if n_total_ag > 0 else np.nan,
            'Pct_negative_partial':  round(100 * n_neg_partial / n_total_ag, 1) if n_total_ag > 0 else np.nan,
            'Consistent_protective_raw':    n_neg_raw    == n_total_ag,  # negative in all age groups
            'Consistent_protective_partial': n_neg_partial == n_total_ag,
        })

    df_dir = pd.DataFrame(direction_rows).sort_values(
        'N_negative_partial', ascending=False
    )
    df_dir.to_csv(
        os.path.join(OUT_DIR, "Sensitivity_DirectionConsistency.csv"),
        index=False, encoding='utf-8-sig'
    )
    try:
        df_dir.to_excel(
            os.path.join(OUT_DIR, "Sensitivity_DirectionConsistency.xlsx"), index=False
        )
    except Exception:
        pass

    n_consistent_raw     = df_dir['Consistent_protective_raw'].sum()
    n_consistent_partial = df_dir['Consistent_protective_partial'].sum()
    total_regions        = len(df_dir)

    print(f"  Regions with uniformly negative direction (raw):     "
          f"{n_consistent_raw}/{total_regions} ({100*n_consistent_raw/total_regions:.1f}%)")
    print(f"  Regions with uniformly negative direction (partial): "
          f"{n_consistent_partial}/{total_regions} ({100*n_consistent_partial/total_regions:.1f}%)")
    print(f"  Regions that CHANGE direction when TotalGM controlled: "
          f"{n_consistent_raw - n_consistent_partial} "
          f"({100*(n_consistent_raw-n_consistent_partial)/total_regions:.1f}%)")
    print("\n[SAVED] Sensitivity_DirectionConsistency.csv / .xlsx")

    # ============================================================
    # WRITE HUMAN-READABLE SUMMARY
    # ============================================================

    summary_path = os.path.join(OUT_DIR, "Sensitivity_Summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("GLOBAL GREY-MATTER SENSITIVITY ANALYSIS\n")
        f.write(f"Run: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 70 + "\n\n")

        f.write("PURPOSE\n")
        f.write("-------\n")
        f.write("Tests whether the uniformly protective SHAP direction (all 100 GM\n")
        f.write("regions show larger volume = lower crash risk) reflects a global\n")
        f.write("grey-matter integrity signal vs. regionally specific contributions.\n\n")

        f.write("NOTE ON ICV NORMALISATION\n")
        f.write("-------------------------\n")
        f.write("All GM volumes are already ICV-normalised (regional volume / ICV)\n")
        f.write("before input to the pipeline. TotalGM is the sum of these 100\n")
        f.write("normalised values = total proportion of ICV occupied by grey matter.\n\n")

        f.write("ANALYSIS 1: INCREMENTAL ROC-AUC (All.Tct only)\n")
        f.write("-" * 50 + "\n")
        df_all = df_inc[df_inc['Accident'] == PRIMARY_CRASH]
        for _, row in df_all.iterrows():
            f.write(f"  {row['AgeLabel']}:  "
                    f"Demographics={row['ModelA_ROC_mean']:.3f}  "
                    f"+TotalGM={row['ModelB_ROC_mean']:.3f} "
                    f"(Δ={row['Delta_A_to_B_ROC']:+.3f})  "
                    f"+100Regions={row['ModelC_ROC_mean']:.3f} "
                    f"(Δ={row['Delta_B_to_C_ROC']:+.3f})\n")

        f.write("\n")
        f.write("ANALYSIS 2-3: DIRECTION CONSISTENCY SUMMARY\n")
        f.write("-" * 50 + "\n")
        f.write(f"  Regions uniformly negative (raw, across all age groups):     "
                f"{n_consistent_raw}/{total_regions} ({100*n_consistent_raw/total_regions:.1f}%)\n")
        f.write(f"  Regions uniformly negative (partial, TotalGM controlled):    "
                f"{n_consistent_partial}/{total_regions} ({100*n_consistent_partial/total_regions:.1f}%)\n")
        f.write(f"  Regions that change direction after TotalGM control:         "
                f"{n_consistent_raw - n_consistent_partial} "
                f"({100*(n_consistent_raw-n_consistent_partial)/total_regions:.1f}%)\n\n")
        f.write("INTERPRETATION GUIDE\n")
        f.write("--------------------\n")
        f.write("If ΔA→B is large (>0.05) and ΔB→C is small (<0.02):\n")
        f.write("  → Global GM drives prediction; regional specificity is minimal.\n")
        f.write("If ΔA→B is modest (<0.05) and ΔB→C is meaningful (>0.05):\n")
        f.write("  → Regional GM contributes beyond global GM; specificity is real.\n")
        f.write("If ≥80% of regions remain negative after TotalGM control:\n")
        f.write("  → The protective direction is not purely a global artefact;\n")
        f.write("    it reflects widespread regional brain-reserve associations.\n")
        f.write("If <50% remain negative after control:\n")
        f.write("  → The SHAP direction may largely reflect total brain size;\n")
        f.write("    this should be disclosed more prominently as a limitation.\n")

    print(f"\n[SAVED] Sensitivity_Summary.txt")

print(f"\nAll outputs saved to: {OUT_DIR}")
print("Done.")
