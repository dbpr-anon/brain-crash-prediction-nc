# -*- coding: utf-8 -*-
"""
postprocess_prauc_stat_tests.py
=============================================================
ANALYSIS PLAN: Items C1, C2

Within-sex pairwise age-group comparisons using PR-AUC (and ROC-AUC),
consistent with the main manuscript's statistical approach.

The existing StatTests_pairwise_age.csv in each sex's output uses
F1-Score as the second metric. This script recomputes the tests using
PR-AUC (extracted from run_metrics Test_PR_AUC column) to match the
main manuscript convention.

For each sex (male, female):
  1. Kruskal-Wallis across 4 age groups (All.Tct only)
     Metrics: ROC-AUC, PR-AUC
  2. If KW significant, pairwise Mann-Whitney U (6 age pairs x 2 metrics = 12 comparisons)
  3. BH-FDR correction across all 12 comparisons simultaneously
  4. Cohen's d from per-bootstrap distributions (more precise than mean+SD formula)

Output columns match main manuscript StatTests_pairwise_age.csv:
  Comparison, Metric, Mean_1, SD_1, n_1, Mean_2, SD_2, n_2,
  U_statistic, p_raw, Cohen_d, p_FDR, sig_FDR_0.05

Inputs:
  output/20260301_1942/sex_male/rfecv-shap/metrics/run_metrics_*.csv
  output/20260301_1942/sex_female/rfecv-shap/metrics/run_metrics_*.csv

Outputs (postprocessed/{timestamp}/prauc_stat_tests/):
  StatTests_PR_AUC_Male.csv    -- pairwise age comparisons, male
  StatTests_PR_AUC_Female.csv  -- pairwise age comparisons, female
  KruskalWallis_PR_AUC_Summary.csv -- KW results for both sexes

Usage:
  python postprocess_prauc_stat_tests.py
  python postprocess_prauc_stat_tests.py --male-dir ... --female-dir ...
"""

import os
import sys
import glob
import argparse
import warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

AGE_GROUPS   = ['30-40', '40-50', '50-60', '60-70']
AGE_LABELS   = {'30-40': '30-39', '40-50': '40-49', '50-60': '50-59', '60-70': '60-69'}
AGE_PAIRS    = list(combinations(AGE_GROUPS, 2))
METRICS      = [('ROC-AUC', 'Test_ROC_AUC'), ('PR-AUC', 'Test_PR_AUC')]
TARGET_CRASH = 'AccidentAll'  # All.Tct only for age comparisons


def parse_args():
    p = argparse.ArgumentParser(description="Within-sex PR-AUC age-group statistical tests")
    p.add_argument('--male-dir',   default=None)
    p.add_argument('--female-dir', default=None)
    p.add_argument('--out-dir',    default=None)
    return p.parse_args()


def find_run_metrics(base_dir):
    pattern = os.path.join(base_dir, 'metrics', 'run_metrics_*.csv')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"run_metrics_*.csv not found in {os.path.join(base_dir, 'metrics')}")
    return sorted(files)[-1]


def cohens_d_from_arrays(a, b):
    """Cohen's d: positive = a > b."""
    pooled_sd = np.sqrt((a.std()**2 + b.std()**2) / 2)
    if pooled_sd == 0:
        return np.nan
    return (a.mean() - b.mean()) / pooled_sd


def run_stat_tests(df, sex_label):
    """
    df: per-bootstrap run_metrics for one sex (filtered to AccidentAll).
    Returns:
      kw_rows (list of dicts): Kruskal-Wallis results per metric
      pair_df (DataFrame):     pairwise comparison rows (pre-FDR)
    """
    # Filter to All.Tct and the 4 main age groups
    sub = df[(df['Accident'] == TARGET_CRASH) & (df['AgeGroup'].isin(AGE_GROUPS))].copy()

    kw_rows = []
    pair_rows = []

    for metric_label, col in METRICS:
        # Build per-age-group distributions
        groups = {ag: sub[sub['AgeGroup'] == ag][col].dropna().values for ag in AGE_GROUPS}

        # Kruskal-Wallis
        valid_groups = [v for v in groups.values() if len(v) >= 3]
        if len(valid_groups) >= 2:
            stat, p = kruskal(*valid_groups)
        else:
            stat, p = np.nan, np.nan

        kw_rows.append({
            'Sex':        sex_label,
            'Metric':     metric_label,
            'KW_H':       round(stat, 3) if not np.isnan(stat) else '',
            'KW_df':      len(valid_groups) - 1,
            'KW_p':       round(p, 4) if not np.isnan(p) else '',
            'KW_sig_0.05': 'yes' if (not np.isnan(p) and p < 0.05) else 'no',
        })

        # Pairwise comparisons (always run, regardless of KW result)
        for ag1, ag2 in AGE_PAIRS:
            v1, v2 = groups[ag1], groups[ag2]
            if len(v1) < 3 or len(v2) < 3:
                continue
            u_stat, p_raw = mannwhitneyu(v1, v2, alternative='two-sided')
            d = cohens_d_from_arrays(v1, v2)
            label1 = AGE_LABELS.get(ag1, ag1)
            label2 = AGE_LABELS.get(ag2, ag2)
            pair_rows.append({
                'Sex':        sex_label,
                'Comparison': f'{label1} vs {label2}',
                'Metric':     metric_label,
                'Mean_1':     round(v1.mean(), 4),
                'SD_1':       round(v1.std(), 4),
                'n_1':        len(v1),
                'Mean_2':     round(v2.mean(), 4),
                'SD_2':       round(v2.std(), 4),
                'n_2':        len(v2),
                'U_statistic': u_stat,
                'p_raw':      p_raw,
                'Cohen_d':    round(d, 4),
            })

    pair_df = pd.DataFrame(pair_rows)
    kw_df   = pd.DataFrame(kw_rows)
    return kw_df, pair_df


def apply_fdr_to_pairs(pair_df):
    """Apply BH-FDR across all 12 comparisons (6 pairs × 2 metrics)."""
    if pair_df.empty:
        return pair_df
    reject, p_fdr, _, _ = multipletests(pair_df['p_raw'].values, method='fdr_bh')
    pair_df = pair_df.copy()
    pair_df['p_raw']       = pair_df['p_raw'].round(4)
    pair_df['p_FDR']       = p_fdr.round(4)
    pair_df['sig_FDR_0.05'] = ['yes' if r else 'no' for r in reject]
    return pair_df


def main():
    args = parse_args()

    base_m = args.male_dir   or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_male',   'rfecv-shap')
    base_f = args.female_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_female', 'rfecv-shap')

    stamp   = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', stamp, 'prauc_stat_tests')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('  Within-sex PR-AUC Age-Group Statistical Tests')
    print(f'  Male dir   : {base_m}')
    print(f'  Female dir : {base_f}')
    print(f'  Output     : {out_dir}')
    print('=' * 60)

    all_kw_rows    = []
    all_pair_dfs   = {}

    for sex_label, base_dir in [('Male', base_m), ('Female', base_f)]:
        print(f'\n[{sex_label}] Loading run_metrics...')
        mfile = find_run_metrics(base_dir)
        df    = pd.read_csv(mfile, encoding='utf-8-sig')
        print(f'  {len(df)} rows loaded')

        kw_df, pair_df = run_stat_tests(df, sex_label)
        pair_df        = apply_fdr_to_pairs(pair_df)
        all_kw_rows.extend(kw_df.to_dict('records'))
        all_pair_dfs[sex_label] = pair_df

        # Save individual sex result
        fname = f'StatTests_PR_AUC_{sex_label.capitalize()}.csv'
        pair_df.to_csv(os.path.join(out_dir, fname), index=False, encoding='utf-8-sig')
        print(f'  Saved: {fname}')

        # Print results
        n_sig = (pair_df['sig_FDR_0.05'] == 'yes').sum()
        print(f'  {n_sig}/{len(pair_df)} comparisons FDR-significant (p_FDR < 0.05)')
        sig_rows = pair_df[pair_df['sig_FDR_0.05'] == 'yes']
        if not sig_rows.empty:
            for _, r in sig_rows.iterrows():
                print(f'    * {r["Comparison"]} | {r["Metric"]} | d={r["Cohen_d"]:.3f} | p_FDR={r["p_FDR"]:.4f}')

    # Save KW summary
    kw_all = pd.DataFrame(all_kw_rows)
    kw_all.to_csv(os.path.join(out_dir, 'KruskalWallis_PR_AUC_Summary.csv'), index=False, encoding='utf-8-sig')

    print('\n--- Kruskal-Wallis Summary ---')
    print(kw_all.to_string(index=False))
    print(f'\n  All outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
