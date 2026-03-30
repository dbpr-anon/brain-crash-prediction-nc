# -*- coding: utf-8 -*-
"""
postprocess_sex_comparison.py
=============================================================
ANALYSIS PLAN: Items B1, B2, B3

Compares male vs female predictive performance per age x crash cell
using per-bootstrap ROC-AUC and PR-AUC distributions.

For each (AgeGroup, Accident) cell:
  - Extract 100 bootstrap ROC-AUC values for male and female
  - Extract 100 bootstrap PR-AUC values for male and female
  - Mann-Whitney U test (two-sided)
  - Cohen's d from mean ± s.d.

BH-FDR correction applied across all cells simultaneously
(one family per metric: ROC-AUC, PR-AUC).

Inputs (authoritative, from ANALYSIS_PLAN.md):
  output/20260301_1942/sex_male/rfecv-shap/metrics/run_metrics_*.csv
  output/20260301_1942/sex_female/rfecv-shap/metrics/run_metrics_*.csv

Outputs (saved to postprocessed/{timestamp}/sex_comparison/):
  SexDiff_ROC_AUC_PerCell.csv  -- per-cell MWU + FDR for ROC-AUC
  SexDiff_PR_AUC_PerCell.csv   -- per-cell MWU + FDR for PR-AUC
  SexDiff_Summary.csv          -- overall summary (% cells male > female, etc.)

Usage:
  python postprocess_sex_comparison.py
  python postprocess_sex_comparison.py --male-dir path/to/male/rfecv-shap --female-dir path/to/female/rfecv-shap
"""

import os
import sys
import glob
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

# Crash type labels
CRASH_LABELS = {
    'Accident01': 'Tct.1',
    'Accident02': 'Tct.2',
    'Accident03': 'Tct.3',
    'Accident04': 'Tct.4',
    'Accident05': 'Tct.5',
    'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}

AGE_LABELS = {
    '30-40': '30-39',
    '40-50': '40-49',
    '50-60': '50-59',
    '60-70': '60-69',
    '30-70': '30-69',
}


def parse_args():
    p = argparse.ArgumentParser(description="Sex comparison: male vs female per bootstrap")
    p.add_argument('--male-dir',   default=None,
                   help='Path to male rfecv-shap directory (default: output/20260301_1942/sex_male/rfecv-shap)')
    p.add_argument('--female-dir', default=None,
                   help='Path to female rfecv-shap directory (default: output/20260301_1942/sex_female/rfecv-shap)')
    p.add_argument('--out-dir',    default=None,
                   help='Output directory (default: postprocessed/{timestamp}/sex_comparison)')
    return p.parse_args()


def find_run_metrics(base_dir):
    """Find run_metrics CSV in the metrics/ subdirectory."""
    pattern = os.path.join(base_dir, 'metrics', 'run_metrics_*.csv')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No run_metrics_*.csv found in {os.path.join(base_dir, 'metrics')}")
    # Use the most recent if multiple
    return sorted(files)[-1]


def cohens_d(mean1, sd1, mean2, sd2):
    """Cohen's d using pooled s.d. Positive = mean1 > mean2."""
    pooled_sd = np.sqrt((sd1**2 + sd2**2) / 2)
    if pooled_sd == 0:
        return np.nan
    return (mean1 - mean2) / pooled_sd


def run_comparison(df_m, df_f, metric_col):
    """
    For each (AgeGroup, Accident) cell, run Mann-Whitney U between
    male and female bootstrap distributions for the given metric.
    Returns a DataFrame with one row per cell + raw p-values.
    """
    rows = []
    for (ag, acc), grp_m in df_m.groupby(['AgeGroup', 'Accident']):
        grp_f = df_f[(df_f['AgeGroup'] == ag) & (df_f['Accident'] == acc)]
        if grp_f.empty:
            continue
        vals_m = grp_m[metric_col].dropna().values
        vals_f = grp_f[metric_col].dropna().values
        if len(vals_m) < 5 or len(vals_f) < 5:
            continue

        stat, p_raw = mannwhitneyu(vals_m, vals_f, alternative='two-sided')
        d = cohens_d(vals_m.mean(), vals_m.std(), vals_f.mean(), vals_f.std())

        rows.append({
            'AgeGroup':      ag,
            'Age Group':     AGE_LABELS.get(ag, ag),
            'Accident':      acc,
            'Crash Type':    CRASH_LABELS.get(acc, acc),
            'Male_n':        len(vals_m),
            'Female_n':      len(vals_f),
            'Male_mean':     round(vals_m.mean(), 4),
            'Male_sd':       round(vals_m.std(), 4),
            'Female_mean':   round(vals_f.mean(), 4),
            'Female_sd':     round(vals_f.std(), 4),
            'U_statistic':   stat,
            'p_raw':         p_raw,
            'Cohen_d':       round(d, 4),
        })

    return pd.DataFrame(rows)


def apply_fdr(df):
    """Apply BH-FDR correction to p_raw column."""
    if df.empty:
        return df
    reject, p_fdr, _, _ = multipletests(df['p_raw'].values, method='fdr_bh')
    df = df.copy()
    df['p_FDR'] = p_fdr
    df['sig_FDR_0.05'] = ['yes' if r else 'no' for r in reject]
    df['p_raw']  = df['p_raw'].round(4)
    df['p_FDR']  = df['p_FDR'].round(4)
    return df


def make_summary(roc_df, pr_df):
    """Create a brief summary table."""
    rows = []
    for label, df in [('ROC-AUC', roc_df), ('PR-AUC', pr_df)]:
        if df.empty:
            continue
        n_cells        = len(df)
        n_male_higher  = (df['Male_mean'] > df['Female_mean']).sum()
        n_female_higher = (df['Male_mean'] < df['Female_mean']).sum()
        n_sig_fdr      = (df['sig_FDR_0.05'] == 'yes').sum() if 'sig_FDR_0.05' in df.columns else 0
        rows.append({
            'Metric': label,
            'N_cells': n_cells,
            'N_male_higher': n_male_higher,
            'N_female_higher': n_female_higher,
            'N_tied': n_cells - n_male_higher - n_female_higher,
            'N_sig_FDR_0.05': n_sig_fdr,
            'Mean_Cohen_d': round(df['Cohen_d'].abs().mean(), 3),
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()

    # Resolve paths
    base_m = args.male_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_male', 'rfecv-shap')
    base_f = args.female_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_female', 'rfecv-shap')

    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', stamp, 'sex_comparison')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('  Sex Comparison: Male vs Female per bootstrap')
    print(f'  Male dir : {base_m}')
    print(f'  Female dir: {base_f}')
    print(f'  Output   : {out_dir}')
    print('=' * 60)

    # Load per-bootstrap metrics
    print('\n[1/5] Loading male run_metrics...')
    m_file = find_run_metrics(base_m)
    df_m = pd.read_csv(m_file, encoding='utf-8-sig')
    print(f'  Loaded {len(df_m)} rows from {os.path.basename(m_file)}')

    print('[2/5] Loading female run_metrics...')
    f_file = find_run_metrics(base_f)
    df_f = pd.read_csv(f_file, encoding='utf-8-sig')
    print(f'  Loaded {len(df_f)} rows from {os.path.basename(f_file)}')

    # Run comparisons
    print('[3/5] Running Mann-Whitney U (ROC-AUC)...')
    roc_df = run_comparison(df_m, df_f, 'Test_ROC_AUC')
    roc_df = apply_fdr(roc_df)
    print(f'  {len(roc_df)} cells compared')

    print('[4/5] Running Mann-Whitney U (PR-AUC)...')
    pr_df  = run_comparison(df_m, df_f, 'Test_PR_AUC')
    pr_df  = apply_fdr(pr_df)
    print(f'  {len(pr_df)} cells compared')

    # Summary
    print('[5/5] Building summary...')
    summary_df = make_summary(roc_df, pr_df)

    # Save
    roc_df.to_csv(os.path.join(out_dir, 'SexDiff_ROC_AUC_PerCell.csv'), index=False, encoding='utf-8-sig')
    pr_df.to_csv(os.path.join(out_dir, 'SexDiff_PR_AUC_PerCell.csv'),   index=False, encoding='utf-8-sig')
    summary_df.to_csv(os.path.join(out_dir, 'SexDiff_Summary.csv'), index=False, encoding='utf-8-sig')

    # Print summary
    print('\n--- Summary ---')
    print(summary_df.to_string(index=False))

    n_sig_roc = (roc_df['sig_FDR_0.05'] == 'yes').sum() if 'sig_FDR_0.05' in roc_df.columns else 0
    n_sig_pr  = (pr_df['sig_FDR_0.05'] == 'yes').sum()  if 'sig_FDR_0.05' in pr_df.columns else 0
    print(f'\n  ROC-AUC: {n_sig_roc}/{len(roc_df)} cells FDR-significant')
    print(f'  PR-AUC : {n_sig_pr}/{len(pr_df)} cells FDR-significant')
    print(f'\n  Output saved: {out_dir}')


if __name__ == '__main__':
    main()
