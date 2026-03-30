# -*- coding: utf-8 -*-
"""
postprocess_summary_tables.py
=============================================================
ANALYSIS PLAN: Items A1, A2, A3, E1, F1, G1, H1

Reads existing output tables for male and female and reformats them
into manuscript-ready supplementary tables.

No new statistical computation (except building ROC-AUC/PR-AUC matrices
from run_metrics to include all 5 age groups including 30-69 pooled).

Tables produced (descriptive filenames, not numbered):
  Male_Performance_Overall.csv     -- overall performance All.Tct by age (from Table2)
  Female_Performance_Overall.csv
  Male_ROC_AUC_AgeCrash.csv        -- ROC-AUC matrix 5 age x 7 crash (from run_metrics)
  Female_ROC_AUC_AgeCrash.csv
  Male_PR_AUC_AgeCrash.csv         -- PR-AUC matrix 5 age x 7 crash (from run_metrics)
  Female_PR_AUC_AgeCrash.csv
  Male_Performance_AllCells.csv    -- complete performance all 35 cells (from SupTable3)
  Female_Performance_AllCells.csv
  Male_DCA_NetBenefit.csv          -- DCA net benefit by age, all 5 groups (from dca_curve files)
  Female_DCA_NetBenefit.csv        -- same for female
  Male_Jaccard_FeatureStability.csv   -- Jaccard stability All.Tct (from FeatureStability_Jaccard)
  Female_Jaccard_FeatureStability.csv
  Male_PermutationTest.csv         -- permutation test results (from PermutationTest_results)
  Female_PermutationTest.csv
  Male_Top15_SHAP.csv              -- top 15 predictors by SHAP (from Table4)
  Female_Top15_SHAP.csv
  MaleFemale_ROC_AUC_Summary.csv   -- side-by-side ROC-AUC by age group
  MaleFemale_PR_AUC_Summary.csv    -- side-by-side PR-AUC by age group

Inputs: output/20260301_1942/sex_male/ and sex_female/ tables/ and metrics/

Usage:
  python postprocess_summary_tables.py
"""

import os
import glob
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

AGE_ORDER = ['30-40', '40-50', '50-60', '60-70', '30-70']   # raw pipeline codes
AGE_LABELS = {
    '30-40': '30-39', '40-50': '40-49',
    '50-60': '50-59', '60-70': '60-69', '30-70': '30-69 (pooled)',
}
CRASH_ORDER = ['Accident01', 'Accident02', 'Accident03', 'Accident04',
               'Accident05', 'Accident06', 'AccidentAll']
CRASH_LABELS = {
    'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
    'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}


def parse_args():
    p = argparse.ArgumentParser(description="Reformat pipeline tables into manuscript-ready CSVs")
    p.add_argument('--male-dir',   default=None)
    p.add_argument('--female-dir', default=None)
    p.add_argument('--out-dir',    default=None)
    return p.parse_args()


def tables_dir(base_dir):
    return os.path.join(base_dir, 'tables')


def load(base_dir, filename):
    path = os.path.join(tables_dir(base_dir), filename)
    if not os.path.isfile(path):
        print(f'  [WARN] File not found: {path}')
        return None
    return pd.read_csv(path, encoding='utf-8-sig')


def save(df, out_dir, filename):
    if df is None or df.empty:
        print(f'  [SKIP] {filename} — no data')
        return
    out = os.path.join(out_dir, filename)
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'  Saved: {filename}')


def add_sex_col(df, sex_label):
    if df is not None:
        df = df.copy()
        df.insert(0, 'Sex', sex_label)
    return df


# ---------------------------------------------------------------------------
# Matrix building from run_metrics (ensures all 5 age groups)
# ---------------------------------------------------------------------------

def find_run_metrics(base_dir):
    pattern = os.path.join(base_dir, 'metrics', 'run_metrics_*.csv')
    files = glob.glob(pattern)
    if not files:
        return None
    return sorted(files)[-1]


def build_matrix_from_metrics(base_dir, metric_col, sex_label, ndigits=3):
    """
    Build wide age-group × crash-type matrix from run_metrics bootstrap data.
    Includes all 5 age groups (30-69 pooled included).
    Values formatted as 'mean±sd'. Returns None if run_metrics not found.
    """
    mfile = find_run_metrics(base_dir)
    if mfile is None:
        print(f'  [WARN] run_metrics not found under {base_dir}')
        return None
    df = pd.read_csv(mfile, encoding='utf-8-sig')

    col_labels = [CRASH_LABELS[c] for c in CRASH_ORDER]
    rows = []
    for ag in AGE_ORDER:
        ag_df = df[df['AgeGroup'] == ag]
        if ag_df.empty:
            continue
        row = {'Age Group': AGE_LABELS[ag]}
        for acc in CRASH_ORDER:
            cell = ag_df[ag_df['Accident'] == acc][metric_col].dropna()
            if len(cell) < 3:
                row[CRASH_LABELS[acc]] = '-'
            else:
                m = round(cell.mean(), ndigits)
                s = round(cell.std(),  ndigits)
                row[CRASH_LABELS[acc]] = f'{m}\u00b1{s}'   # ±
        rows.append(row)

    if not rows:
        return None
    out = pd.DataFrame(rows, columns=['Age Group'] + col_labels)
    out.insert(0, 'Sex', sex_label)
    return out


# ---------------------------------------------------------------------------
# Individual table processors
# ---------------------------------------------------------------------------

def process_perf_table(df, sex_label):
    """Add Sex column to Table2."""
    if df is None:
        return None
    df = df.copy()
    df.insert(0, 'Sex', sex_label)
    return df


def process_jaccard(df, sex_label):
    """Filter to All.Tct, add Sex."""
    if df is None:
        return None
    df = df.copy()
    if 'Crash Type' in df.columns:
        df = df[df['Crash Type'] == 'All.Tct'].copy()
    elif 'Accident' in df.columns:
        df = df[df['Accident'] == 'AccidentAll'].copy()
    df.insert(0, 'Sex', sex_label)
    return df


def process_permutation(df, sex_label):
    """Add Sex, map Crash Type labels."""
    if df is None:
        return None
    df = df.copy()
    if 'Crash Type' not in df.columns and 'Accident' in df.columns:
        df['Crash Type'] = df['Accident'].map(CRASH_LABELS).fillna(df['Accident'])
    if 'Age Group (display)' in df.columns:
        df = df.rename(columns={'Age Group (display)': 'Age Group'})
    df.insert(0, 'Sex', sex_label)
    return df


def build_dca_from_curves(base_dir, sex_label, key_thresholds=None):
    """
    Build DCA summary from per-cell dca_curve_*.csv files.
    Reads all 5 age groups including 30-69 pooled (30-70 internal code).
    Falls back to Table5_DCA_summary.csv if curve files not found.
    """
    if key_thresholds is None:
        key_thresholds = [0.01, 0.05, 0.10, 0.20, 0.50]

    # dca/ lives at rfecv-shap/dca/
    dca_dir = os.path.join(base_dir, 'dca')
    if not os.path.isdir(dca_dir):
        dca_dir = os.path.join(os.path.dirname(base_dir), 'dca')
    if not os.path.isdir(dca_dir):
        print(f'  [WARN] dca/ directory not found under {base_dir}')
        return None

    rows = []
    for ag in AGE_ORDER:
        pattern = os.path.join(dca_dir, f'dca_curve_{ag}_AccidentAll_*.csv')
        files = glob.glob(pattern)
        if not files:
            continue
        dca_sub = pd.read_csv(sorted(files)[-1])
        if dca_sub.empty:
            continue
        row = {'Age Group': AGE_LABELS[ag]}
        peak_nb = float(dca_sub['NB_model'].max())
        opt_thresh = float(dca_sub.loc[dca_sub['NB_model'].idxmax(), 'threshold'])
        row['Peak NB (model)'] = round(peak_nb, 4)
        row['Optimal Threshold'] = round(opt_thresh, 3)
        for t in key_thresholds:
            match = dca_sub[np.isclose(dca_sub['threshold'], t, atol=0.001)]
            row[f'NB at t={t}'] = round(float(match['NB_model'].values[0]), 4) if len(match) > 0 else '-'
        rows.append(row)

    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.insert(0, 'Sex', sex_label)
    return df


def process_top15(df, sex_label):
    """Add Sex column to Table4 top-15 predictors."""
    if df is None:
        return None
    df = df.copy()
    df.insert(0, 'Sex', sex_label)
    return df


def make_performance_comparison(df_m, df_f, metric='ROC-AUC'):
    """Side-by-side age group comparison from Table2."""
    if df_m is None or df_f is None:
        return None
    if metric not in df_m.columns or metric not in df_f.columns:
        return None
    m = df_m[['Age Group', metric]].copy().rename(columns={metric: f'{metric}_Male'})
    f = df_f[['Age Group', metric]].copy().rename(columns={metric: f'{metric}_Female'})
    return m.merge(f, on='Age Group')


def main():
    args = parse_args()

    base_m  = args.male_dir   or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_male',   'rfecv-shap')
    base_f  = args.female_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_female', 'rfecv-shap')
    stamp   = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', stamp, 'summary_tables')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('  Summary Tables: Performance, Calibration, DCA, Stability')
    print(f'  Output: {out_dir}')
    print('=' * 60)

    # Load source tables
    print('\nLoading source tables...')
    t2_m  = load(base_m, 'Table2_overall_performance.csv')
    t2_f  = load(base_f, 'Table2_overall_performance.csv')
    st3_m = load(base_m, 'SupTable3_complete_performance.csv')
    st3_f = load(base_f, 'SupTable3_complete_performance.csv')
    jac_m = load(base_m, 'FeatureStability_Jaccard.csv')
    jac_f = load(base_f, 'FeatureStability_Jaccard.csv')
    perm_m = load(base_m, 'PermutationTest_results.csv')
    perm_f = load(base_f, 'PermutationTest_results.csv')
    t4_m  = load(base_m, 'Table4_top15_predictors.csv')
    t4_f  = load(base_f, 'Table4_top15_predictors.csv')

    print('\nSaving output tables...')

    # Overall performance (Table2) — 5 age groups
    save(process_perf_table(t2_m, 'Male'),   out_dir, 'Male_Performance_Overall.csv')
    save(process_perf_table(t2_f, 'Female'), out_dir, 'Female_Performance_Overall.csv')

    # ROC-AUC and PR-AUC matrices from run_metrics — ensures all 5 age groups
    print('  Building ROC-AUC and PR-AUC matrices from run_metrics (5 age groups)...')
    roc_m = build_matrix_from_metrics(base_m, 'Test_ROC_AUC', 'Male')
    roc_f = build_matrix_from_metrics(base_f, 'Test_ROC_AUC', 'Female')
    pr_m  = build_matrix_from_metrics(base_m, 'Test_PR_AUC',  'Male')
    pr_f  = build_matrix_from_metrics(base_f, 'Test_PR_AUC',  'Female')
    save(roc_m, out_dir, 'Male_ROC_AUC_AgeCrash.csv')
    save(roc_f, out_dir, 'Female_ROC_AUC_AgeCrash.csv')
    save(pr_m,  out_dir, 'Male_PR_AUC_AgeCrash.csv')
    save(pr_f,  out_dir, 'Female_PR_AUC_AgeCrash.csv')

    # Complete performance all cells (SupTable3) — 5 age groups
    save(add_sex_col(st3_m, 'Male'),   out_dir, 'Male_Performance_AllCells.csv')
    save(add_sex_col(st3_f, 'Female'), out_dir, 'Female_Performance_AllCells.csv')

    # DCA — built from dca_curve_*.csv files to include all 5 age groups
    # (pipeline Table5/SupTable6 may only have 4 rows if run before 2026-03-04 fix)
    print('  Building DCA tables from dca_curve files (5 age groups)...')
    dca_m = build_dca_from_curves(base_m, 'Male')
    dca_f = build_dca_from_curves(base_f, 'Female')
    save(dca_m, out_dir, 'Male_DCA_NetBenefit.csv')
    save(dca_f, out_dir, 'Female_DCA_NetBenefit.csv')

    # Jaccard stability (All.Tct only) — 5 age groups
    save(process_jaccard(jac_m, 'Male'),   out_dir, 'Male_Jaccard_FeatureStability.csv')
    save(process_jaccard(jac_f, 'Female'), out_dir, 'Female_Jaccard_FeatureStability.csv')

    # Permutation tests — 5 age groups x available crash types
    save(process_permutation(perm_m, 'Male'),   out_dir, 'Male_PermutationTest.csv')
    save(process_permutation(perm_f, 'Female'), out_dir, 'Female_PermutationTest.csv')

    # Top 15 predictors by SHAP
    save(process_top15(t4_m, 'Male'),   out_dir, 'Male_Top15_SHAP.csv')
    save(process_top15(t4_f, 'Female'), out_dir, 'Female_Top15_SHAP.csv')

    # Side-by-side summaries
    roc_compare = make_performance_comparison(t2_m, t2_f, 'ROC-AUC')
    pr_compare  = make_performance_comparison(t2_m, t2_f, 'PR-AUC')
    save(roc_compare, out_dir, 'MaleFemale_ROC_AUC_Summary.csv')
    save(pr_compare,  out_dir, 'MaleFemale_PR_AUC_Summary.csv')

    print(f'\n  All outputs saved to: {out_dir}')

    # Quick performance print
    print('\n--- ROC-AUC and PR-AUC by Sex and Age Group ---')
    if t2_m is not None and t2_f is not None:
        for col in ['ROC-AUC', 'PR-AUC']:
            if col in t2_m.columns and col in t2_f.columns:
                print(f'\n  {col}:')
                for _, rm in t2_m.iterrows():
                    rf_row = t2_f[t2_f['Age Group'] == rm['Age Group']]
                    if not rf_row.empty:
                        print(f'    {rm["Age Group"]}: Male={rm[col]} | Female={rf_row.iloc[0][col]}')

    if roc_m is not None:
        print('\n--- ROC-AUC matrix (5 age groups, All.Tct column) ---')
        print(roc_m[['Age Group', 'All.Tct']].to_string(index=False))
    if dca_m is not None:
        print('\n--- DCA Net Benefit (Male, t=0.01) ---')
        print(dca_m[['Age Group', 'Peak NB (model)', 'Optimal Threshold']].to_string(index=False))


if __name__ == '__main__':
    main()
