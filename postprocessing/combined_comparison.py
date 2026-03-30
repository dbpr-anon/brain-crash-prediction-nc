# -*- coding: utf-8 -*-
"""
postprocess_combined_comparison.py
=============================================================
ANALYSIS PLAN: Items I1, I2

Compares sex-stratified models (male, female) against the pooled
combined model once the combined pipeline run is complete.

Key questions:
  I1: How does the combined model perform vs male-only / female-only?
  I2: Does sex stratification improve performance over the pooled model?
      Comparison is per age x crash cell using per-bootstrap distributions.

NOTE: This script requires the combined (sex_all) pipeline to have finished.
It checks for the combined output directory and exits gracefully if not found.
Run this script after the combined pipeline completes.

To find the combined output path, check:
  output/{timestamp}/sex_all/rfecv-shap/
or look in logs/ for the run_sex_combined.log completion message.

Inputs:
  output/{stamp}/sex_male/rfecv-shap/metrics/run_metrics_*.csv
  output/{stamp}/sex_female/rfecv-shap/metrics/run_metrics_*.csv
  output/{stamp}/sex_all/rfecv-shap/metrics/run_metrics_*.csv     ← REQUIRED

Outputs (postprocessed/{timestamp}/combined_comparison/):
  Combined_vs_Male_ROC_AUC.csv     -- per-cell MWU: combined vs male
  Combined_vs_Female_ROC_AUC.csv   -- per-cell MWU: combined vs female
  Combined_vs_Male_PR_AUC.csv
  Combined_vs_Female_PR_AUC.csv
  I1_Performance_ThreeWay.csv      -- male, female, combined side-by-side
  I2_Stratification_Benefit.csv    -- delta ROC-AUC from stratification
  Summary_combined_comparison.txt  -- human-readable summary

Usage:
  python postprocess_combined_comparison.py --combined-dir path/to/sex_all/rfecv-shap
  python postprocess_combined_comparison.py  # (uses default path; exits if not found)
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

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

AGE_LABELS = {'30-40': '30-39', '40-50': '40-49', '50-60': '50-59', '60-70': '60-69', '30-70': '30-69'}
CRASH_LABELS = {
    'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
    'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}


def parse_args():
    p = argparse.ArgumentParser(description="Compare sex-stratified vs combined (pooled) models")
    p.add_argument('--male-dir',     default=None)
    p.add_argument('--female-dir',   default=None)
    p.add_argument('--combined-dir', default=None,
                   help='Path to sex_all/rfecv-shap/ directory')
    p.add_argument('--out-dir',      default=None)
    p.add_argument('--stamp',        default=DEFAULT_STAMP,
                   help='Run timestamp for default paths (default: 20260301_1942)')
    return p.parse_args()


def find_run_metrics(base_dir):
    pattern = os.path.join(base_dir, 'metrics', 'run_metrics_*.csv')
    files = glob.glob(pattern)
    if not files:
        return None
    return sorted(files)[-1]


def cohens_d(a, b):
    pooled_sd = np.sqrt((a.std()**2 + b.std()**2) / 2)
    if pooled_sd == 0:
        return np.nan
    return (a.mean() - b.mean()) / pooled_sd


def compare_two(df_a, df_b, metric_col, label_a, label_b):
    """Mann-Whitney U for each cell; returns DataFrame with raw p-values."""
    rows = []
    for (ag, acc), grp_a in df_a.groupby(['AgeGroup', 'Accident']):
        grp_b = df_b[(df_b['AgeGroup'] == ag) & (df_b['Accident'] == acc)]
        if grp_b.empty:
            continue
        vals_a = grp_a[metric_col].dropna().values
        vals_b = grp_b[metric_col].dropna().values
        if len(vals_a) < 3 or len(vals_b) < 3:
            continue
        u, p_raw = mannwhitneyu(vals_a, vals_b, alternative='two-sided')
        d = cohens_d(vals_a, vals_b)
        rows.append({
            'AgeGroup':        ag,
            'Age Group':       AGE_LABELS.get(ag, ag),
            'Accident':        acc,
            'Crash Type':      CRASH_LABELS.get(acc, acc),
            f'{label_a}_mean': round(vals_a.mean(), 4),
            f'{label_a}_sd':   round(vals_a.std(), 4),
            f'{label_a}_n':    len(vals_a),
            f'{label_b}_mean': round(vals_b.mean(), 4),
            f'{label_b}_sd':   round(vals_b.std(), 4),
            f'{label_b}_n':    len(vals_b),
            'U_statistic':     u,
            'p_raw':           p_raw,
            'Cohen_d':         round(d, 4),
            'Delta':           round(vals_a.mean() - vals_b.mean(), 4),  # positive = label_a better
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        reject, p_fdr, _, _ = multipletests(df['p_raw'].values, method='fdr_bh')
        df['p_raw']        = df['p_raw'].round(4)
        df['p_FDR']        = p_fdr.round(4)
        df['sig_FDR_0.05'] = ['yes' if r else 'no' for r in reject]
    return df


def make_three_way(df_m, df_f, df_c, metric_col):
    """Side-by-side: male, female, combined per cell."""
    rows = []
    all_cells = pd.concat([
        df_m[['AgeGroup', 'Accident']],
        df_f[['AgeGroup', 'Accident']],
        df_c[['AgeGroup', 'Accident']],
    ]).drop_duplicates()

    for _, cell in all_cells.iterrows():
        ag, acc = cell['AgeGroup'], cell['Accident']
        gm = df_m[(df_m['AgeGroup'] == ag) & (df_m['Accident'] == acc)][metric_col].dropna()
        gf = df_f[(df_f['AgeGroup'] == ag) & (df_f['Accident'] == acc)][metric_col].dropna()
        gc = df_c[(df_c['AgeGroup'] == ag) & (df_c['Accident'] == acc)][metric_col].dropna()
        rows.append({
            'Age Group':  AGE_LABELS.get(ag, ag),
            'Crash Type': CRASH_LABELS.get(acc, acc),
            'Male_mean':  round(gm.mean(), 4) if len(gm) else np.nan,
            'Male_sd':    round(gm.std(), 4)  if len(gm) else np.nan,
            'Female_mean': round(gf.mean(), 4) if len(gf) else np.nan,
            'Female_sd':   round(gf.std(), 4)  if len(gf) else np.nan,
            'Combined_mean': round(gc.mean(), 4) if len(gc) else np.nan,
            'Combined_sd':   round(gc.std(), 4)  if len(gc) else np.nan,
            'Best_sex_stratified': (
                'Male'   if (len(gm) and len(gc) and gm.mean() > gc.mean()) else
                'Female' if (len(gf) and len(gc) and gf.mean() > gc.mean()) else
                'Combined'
            ),
        })
    return pd.DataFrame(rows)


def write_summary(three_way_roc, cvc_roc, cvf_roc, out_path):
    lines = [
        "Sex-stratified vs Combined Model Comparison",
        "=" * 60,
        "",
        "QUESTION: Does sex stratification improve prediction over pooled analysis?",
        "",
        "ROC-AUC — All.Tct cells (Male vs Combined):",
    ]
    for _, r in cvc_roc[cvc_roc['Crash Type'] == 'All.Tct'].iterrows():
        sig = r.get('sig_FDR_0.05', '?')
        lines.append(
            f"  {r['Age Group']}: Male={r.get('Male_mean', '?'):.4f} vs Combined={r.get('Combined_mean', '?'):.4f} "
            f"delta={r['Delta']:+.4f}  FDR-sig={sig}"
        )
    lines += [
        "",
        "ROC-AUC — All.Tct cells (Female vs Combined):",
    ]
    for _, r in cvf_roc[cvf_roc['Crash Type'] == 'All.Tct'].iterrows():
        sig = r.get('sig_FDR_0.05', '?')
        lines.append(
            f"  {r['Age Group']}: Female={r.get('Female_mean', '?'):.4f} vs Combined={r.get('Combined_mean', '?'):.4f} "
            f"delta={r['Delta']:+.4f}  FDR-sig={sig}"
        )

    if not three_way_roc.empty:
        n_male_wins = (three_way_roc['Best_sex_stratified'] == 'Male').sum()
        n_female_wins = (three_way_roc['Best_sex_stratified'] == 'Female').sum()
        n_combined_wins = (three_way_roc['Best_sex_stratified'] == 'Combined').sum()
        lines += [
            "",
            f"Overall: Male best in {n_male_wins} cells, Female best in {n_female_wins} cells, "
            f"Combined best in {n_combined_wins} cells",
        ]

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main():
    args = parse_args()

    stamp  = args.stamp
    base_m = args.male_dir     or os.path.join(SCRIPT_DIR, 'output', stamp, 'sex_male',   'rfecv-shap')
    base_f = args.female_dir   or os.path.join(SCRIPT_DIR, 'output', stamp, 'sex_female', 'rfecv-shap')
    base_c = args.combined_dir or os.path.join(SCRIPT_DIR, 'output', stamp, 'sex_all',    'rfecv-shap')

    out_stamp = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir   = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', out_stamp, 'combined_comparison')

    print('=' * 60)
    print('  Combined Model Comparison (requires completed sex_all run)')
    print(f'  Combined dir: {base_c}')
    print('=' * 60)

    # Check if combined run is available
    c_file = find_run_metrics(base_c)
    if c_file is None:
        print('\n[SKIP] Combined (sex_all) run_metrics not found.')
        print('  The combined pipeline has not finished yet.')
        print(f'  Expected location: {os.path.join(base_c, "metrics", "run_metrics_*.csv")}')
        print('  Re-run this script after the combined pipeline completes.')
        sys.exit(0)

    os.makedirs(out_dir, exist_ok=True)

    print('\n[1/4] Loading run_metrics for all three groups...')
    m_file = find_run_metrics(base_m)
    f_file = find_run_metrics(base_f)

    if not m_file or not f_file:
        print('[ERROR] Male or female run_metrics not found. Run sex_male and sex_female first.')
        sys.exit(1)

    df_m = pd.read_csv(m_file, encoding='utf-8-sig')
    df_f = pd.read_csv(f_file, encoding='utf-8-sig')
    df_c = pd.read_csv(c_file, encoding='utf-8-sig')
    print(f'  Male: {len(df_m)} rows | Female: {len(df_f)} rows | Combined: {len(df_c)} rows')

    print('[2/4] Comparing combined vs male (ROC-AUC, PR-AUC)...')
    cvc_roc = compare_two(df_c, df_m, 'Test_ROC_AUC', 'Combined', 'Male')
    cvc_pr  = compare_two(df_c, df_m, 'Test_PR_AUC',  'Combined', 'Male')

    print('[3/4] Comparing combined vs female (ROC-AUC, PR-AUC)...')
    cvf_roc = compare_two(df_c, df_f, 'Test_ROC_AUC', 'Combined', 'Female')
    cvf_pr  = compare_two(df_c, df_f, 'Test_PR_AUC',  'Combined', 'Female')

    print('[4/4] Building three-way comparison table...')
    three_roc = make_three_way(df_m, df_f, df_c, 'Test_ROC_AUC')
    three_pr  = make_three_way(df_m, df_f, df_c, 'Test_PR_AUC')

    # Save
    cvc_roc.to_csv(os.path.join(out_dir, 'Combined_vs_Male_ROC_AUC.csv'),   index=False, encoding='utf-8-sig')
    cvc_pr.to_csv( os.path.join(out_dir, 'Combined_vs_Male_PR_AUC.csv'),    index=False, encoding='utf-8-sig')
    cvf_roc.to_csv(os.path.join(out_dir, 'Combined_vs_Female_ROC_AUC.csv'), index=False, encoding='utf-8-sig')
    cvf_pr.to_csv( os.path.join(out_dir, 'Combined_vs_Female_PR_AUC.csv'),  index=False, encoding='utf-8-sig')
    three_roc.to_csv(os.path.join(out_dir, 'I1_Performance_ThreeWay_ROC.csv'), index=False, encoding='utf-8-sig')
    three_pr.to_csv( os.path.join(out_dir, 'I1_Performance_ThreeWay_PR.csv'),  index=False, encoding='utf-8-sig')
    write_summary(three_roc, cvc_roc, cvf_roc, os.path.join(out_dir, 'Summary_combined_comparison.txt'))

    print('\n--- Three-Way ROC-AUC (All.Tct) ---')
    subset = three_roc[three_roc['Crash Type'] == 'All.Tct'][
        ['Age Group', 'Male_mean', 'Female_mean', 'Combined_mean', 'Best_sex_stratified']]
    print(subset.to_string(index=False))
    print(f'\n  All outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
