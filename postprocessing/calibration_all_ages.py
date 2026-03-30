# -*- coding: utf-8 -*-
"""
postprocess_calibration_all_ages.py
=============================================================
ADDRESSES: The SupTable12 limitation

The pipeline only exported SupTable12_calibration_3039_by_crash.csv for
the 30-39 age group (hardcoded: AgeGroup == '30-40').

This script reads calibration_summary_*.csv — which already contains full
calibration data (including intercept + slope with 95% CIs) for ALL age
groups and ALL crash types — and exports clean, manuscript-ready tables:

  1. Full calibration table: all age groups x all crash types (34 cells)
     Columns: Age Group, Crash Type, N, Brier, MACE, ICI, E50, E90,
              Cal_intercept [95% CI], Cal_slope [95% CI]
  2. Crash-type breakdown per age group (one section per age, like ST12 but complete)
  3. Same for female

Inputs:
  sex_male/rfecv-shap/calibration/calibration_summary_*.csv
  sex_female/rfecv-shap/calibration/calibration_summary_*.csv

Outputs (postprocessed/{timestamp}/calibration_all_ages/):
  Calibration_Male_AllAgesCrash.csv    -- full male calibration table (all ages x crash)
  Calibration_Female_AllAgesCrash.csv  -- full female calibration table
  Calibration_MaleFemale_ICI_E90.csv   -- male + female side by side (ICI, E90 only)

Usage:
  python postprocess_calibration_all_ages.py
"""

import os
import glob
import argparse
import warnings
from datetime import datetime

import pandas as pd

warnings.filterwarnings('ignore')

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

AGE_ORDER = ['30-40', '40-50', '50-60', '60-70', '30-70']
AGE_LABELS = {
    '30-40': '30-39', '40-50': '40-49',
    '50-60': '50-59', '60-70': '60-69', '30-70': '30-69 (pooled)',
}
CRASH_LABELS = {
    'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
    'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}
CRASH_ORDER = ['AccidentAll', 'Accident01', 'Accident02', 'Accident03',
               'Accident04', 'Accident05', 'Accident06']


def parse_args():
    p = argparse.ArgumentParser(description="Full calibration breakdown for all age groups")
    p.add_argument('--male-dir',   default=None)
    p.add_argument('--female-dir', default=None)
    p.add_argument('--out-dir',    default=None)
    return p.parse_args()


def find_cal_summary(base_dir):
    pattern = os.path.join(base_dir, 'calibration', 'calibration_summary_*.csv')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"calibration_summary_*.csv not found in {os.path.join(base_dir, 'calibration')}")
    return sorted(files)[-1]


def fmt_ci(val, lo, hi, ndigits=3):
    """Format value [lo, hi] string."""
    if pd.isna(val):
        return ''
    return f"{round(val, ndigits)} [{round(lo, ndigits)}, {round(hi, ndigits)}]"


def load_and_format(base_dir, sex_label):
    """Load calibration_summary and return formatted DataFrame."""
    fpath = find_cal_summary(base_dir)
    df = pd.read_csv(fpath, encoding='utf-8-sig')

    # Add display labels
    df['Age Group']  = df['AgeGroup'].map(AGE_LABELS).fillna(df['AgeGroup'])
    df['Crash Type'] = df['Accident'].map(CRASH_LABELS).fillna(df['Accident'])
    df['Sex']        = sex_label

    # Format CI columns
    df['Cal_intercept_fmt'] = df.apply(
        lambda r: fmt_ci(r['Cal_intercept'], r['Cal_intercept_lo'], r['Cal_intercept_hi']), axis=1)
    df['Cal_slope_fmt'] = df.apply(
        lambda r: fmt_ci(r['Cal_slope'], r['Cal_slope_lo'], r['Cal_slope_hi']), axis=1)

    # Round numeric columns
    for col in ['Brier', 'MACE', 'ICI', 'E50', 'E90']:
        df[col] = df[col].round(4)

    # Sort by age then crash order
    age_cat   = pd.Categorical(df['AgeGroup'],   categories=AGE_ORDER,   ordered=True)
    crash_cat = pd.Categorical(df['Accident'],    categories=CRASH_ORDER, ordered=True)
    df['_age_sort']   = age_cat
    df['_crash_sort'] = crash_cat
    df = df.sort_values(['_age_sort', '_crash_sort']).drop(columns=['_age_sort', '_crash_sort'])

    # Select and rename output columns
    out_cols = ['Sex', 'Age Group', 'Crash Type', 'N',
                'Brier', 'MACE', 'ICI', 'E50', 'E90',
                'Cal_intercept_fmt', 'Cal_slope_fmt']
    df = df[[c for c in out_cols if c in df.columns]].copy()
    df = df.rename(columns={
        'Cal_intercept_fmt': 'Cal_intercept [95% CI]',
        'Cal_slope_fmt':     'Cal_slope [95% CI]',
    })
    return df


def make_combined(df_m, df_f):
    """
    Side-by-side comparison: for each (Age Group, Crash Type),
    show ICI and E90 for male and female.
    """
    m_sub = df_m[['Age Group', 'Crash Type', 'N', 'ICI', 'E90']].copy()
    f_sub = df_f[['Age Group', 'Crash Type', 'N', 'ICI', 'E90']].copy()
    m_sub = m_sub.rename(columns={'N': 'N_male', 'ICI': 'ICI_male', 'E90': 'E90_male'})
    f_sub = f_sub.rename(columns={'N': 'N_female', 'ICI': 'ICI_female', 'E90': 'E90_female'})
    merged = m_sub.merge(f_sub, on=['Age Group', 'Crash Type'], how='outer')
    merged['ICI_diff_MF'] = (merged['ICI_male'] - merged['ICI_female']).round(4)
    return merged


def main():
    args = parse_args()

    base_m  = args.male_dir   or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_male',   'rfecv-shap')
    base_f  = args.female_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_female', 'rfecv-shap')
    stamp   = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', stamp, 'calibration_all_ages')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('  Full Calibration: All Age Groups x All Crash Types')
    print(f'  Output: {out_dir}')
    print('=' * 60)

    print('\n[1/3] Loading male calibration summary...')
    df_m = load_and_format(base_m, 'Male')
    print(f'  {len(df_m)} cells loaded')
    df_m.to_csv(os.path.join(out_dir, 'Calibration_Male_AllAgesCrash.csv'), index=False, encoding='utf-8-sig')

    print('[2/3] Loading female calibration summary...')
    df_f = load_and_format(base_f, 'Female')
    print(f'  {len(df_f)} cells loaded')
    df_f.to_csv(os.path.join(out_dir, 'Calibration_Female_AllAgesCrash.csv'), index=False, encoding='utf-8-sig')

    print('[3/3] Building combined ICI/E90 comparison...')
    combined = make_combined(df_m, df_f)
    combined.to_csv(os.path.join(out_dir, 'Calibration_MaleFemale_ICI_E90.csv'), index=False, encoding='utf-8-sig')

    # Print key results (All.Tct only)
    print('\n--- All.Tct Calibration: Male ---')
    m_all = df_m[df_m['Crash Type'] == 'All.Tct'][['Age Group', 'Brier', 'ICI', 'E90', 'Cal_intercept [95% CI]', 'Cal_slope [95% CI]']]
    print(m_all.to_string(index=False))

    print('\n--- All.Tct Calibration: Female ---')
    f_all = df_f[df_f['Crash Type'] == 'All.Tct'][['Age Group', 'Brier', 'ICI', 'E90', 'Cal_intercept [95% CI]', 'Cal_slope [95% CI]']]
    print(f_all.to_string(index=False))

    print(f'\n  All outputs saved to: {out_dir}')
    print('  NOTE: This supersedes SupTable12 (previously only 30-39).')
    print('        Use Calibration_Male/Female_AllAgesCrash.csv for all age groups.')


if __name__ == '__main__':
    main()
