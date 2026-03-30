# -*- coding: utf-8 -*-
"""
postprocess_shap_analysis.py
=============================================================
ANALYSIS PLAN: Items D1, D2, D3, D4

SHAP feature analysis across sexes:
  D1 — Top 15 brain-region predictors per sex (overall, All.Tct)
  D2 — Top 10 predictors per sex x age group (All.Tct)
  D3 — Jaccard overlap of top-N features between male and female
  D4 — Direction consistency across sexes (SHAP_MeanDir sign)

Inputs:
  sex_male/rfecv-shap/shap/shap_overall_summary_*.csv
  sex_female/rfecv-shap/shap/shap_overall_summary_*.csv
  sex_male/rfecv-shap/shap/shap_by_age_*.csv
  sex_female/rfecv-shap/shap/shap_by_age_*.csv

Outputs (postprocessed/{timestamp}/shap_analysis/):
  SHAP_Top15_MaleFemale_Overall.csv      -- side-by-side overall ranking (top 15)
  SHAP_Top10_ByAge_MaleFemale.csv        -- top-10 per age x sex
  SHAP_Jaccard_SexOverall.csv            -- Jaccard for top-10/15/20 overall
  SHAP_Jaccard_SexByAge.csv              -- Jaccard per age group
  SHAP_DirectionConsistency_MaleFemale.csv -- per-feature direction check across sexes
  SHAP_SharedRegions_MaleFemale.txt      -- human-readable: shared vs sex-specific regions

Usage:
  python postprocess_shap_analysis.py
  python postprocess_shap_analysis.py --male-dir ... --female-dir ...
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

AGE_GROUPS = ['30-40', '40-50', '50-60', '60-70']
AGE_LABELS = {'30-40': '30-39', '40-50': '40-49', '50-60': '50-59', '60-70': '60-69'}

DEMO_FEATURES = {'Age', 'Sex', 'AvgDriveKM'}  # exclude from brain-region-only rankings


def parse_args():
    p = argparse.ArgumentParser(description="SHAP analysis: sex comparison, Jaccard overlap, direction")
    p.add_argument('--male-dir',   default=None)
    p.add_argument('--female-dir', default=None)
    p.add_argument('--out-dir',    default=None)
    p.add_argument('--top-n',      type=int, nargs='+', default=[10, 15, 20],
                   help='Top-N values to compute Jaccard for (default: 10 15 20)')
    return p.parse_args()


def find_shap_file(base_dir, pattern):
    files = glob.glob(os.path.join(base_dir, 'shap', pattern))
    if not files:
        raise FileNotFoundError(f"No file matching {pattern} in {os.path.join(base_dir, 'shap')}")
    return sorted(files)[-1]


def load_overall_shap(base_dir):
    """Load shap_overall_summary_*.csv and return sorted by SHAP_MeanAbs_mean descending."""
    fpath = find_shap_file(base_dir, 'shap_overall_summary_*.csv')
    df = pd.read_csv(fpath, encoding='utf-8-sig')
    # Ensure consistent column names
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values('SHAP_MeanAbs_mean', ascending=False).reset_index(drop=True)
    df['Overall_rank'] = df.index + 1
    return df


def load_age_shap(base_dir):
    """Load shap_by_age_*.csv. Returns DataFrame with AgeGroup column."""
    fpath = find_shap_file(base_dir, 'shap_by_age_*.csv')
    df = pd.read_csv(fpath, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    return df


def jaccard(set_a, set_b):
    """Jaccard similarity J(A,B) = |A∩B| / |A∪B|."""
    a, b = set(set_a), set(set_b)
    if len(a | b) == 0:
        return np.nan
    return len(a & b) / len(a | b)


# ---- D1: Top 15 brain regions per sex (overall) ----

def make_d1(shap_m, shap_f, top_n=15):
    """Side-by-side table: rank, feature, SHAP values for male and female."""
    brain_m = shap_m[~shap_m['Feature'].isin(DEMO_FEATURES)].copy()
    brain_f = shap_f[~shap_f['Feature'].isin(DEMO_FEATURES)].copy()

    brain_m = brain_m.head(top_n).reset_index(drop=True)
    brain_f = brain_f.head(top_n).reset_index(drop=True)

    rows = []
    for i in range(max(len(brain_m), len(brain_f))):
        row = {'Rank': i + 1}
        if i < len(brain_m):
            r = brain_m.iloc[i]
            row['Male_Feature']       = r['Feature']
            row['Male_SHAP_MeanAbs']  = round(r['SHAP_MeanAbs_mean'], 5)
            row['Male_SHAP_MeanDir']  = round(r['SHAP_MeanDir_mean'], 5)
            row['Male_Direction']     = 'larger→lower risk' if r['SHAP_MeanDir_mean'] < 0 else 'larger→higher risk'
        if i < len(brain_f):
            r = brain_f.iloc[i]
            row['Female_Feature']       = r['Feature']
            row['Female_SHAP_MeanAbs']  = round(r['SHAP_MeanAbs_mean'], 5)
            row['Female_SHAP_MeanDir']  = round(r['SHAP_MeanDir_mean'], 5)
            row['Female_Direction']     = 'larger→lower risk' if r['SHAP_MeanDir_mean'] < 0 else 'larger→higher risk'
        rows.append(row)

    return pd.DataFrame(rows)


# ---- D2: Top 10 per sex x age group ----

def make_d2(shap_by_age_m, shap_by_age_f, top_n=10, crash='AccidentAll'):
    """Top-N brain regions per age group x sex."""
    rows = []
    for ag in AGE_GROUPS:
        for sex_label, df in [('Male', shap_by_age_m), ('Female', shap_by_age_f)]:
            sub = df[
                (df['AgeGroup'] == ag) &
                (df.get('Accident', pd.Series(['AccidentAll'] * len(df))) == crash) if 'Accident' in df.columns
                else (df['AgeGroup'] == ag)
            ].copy()

            sub = sub[~sub['Feature'].isin(DEMO_FEATURES)]
            if 'SHAP_MeanAbs_mean' in sub.columns:
                sub = sub.sort_values('SHAP_MeanAbs_mean', ascending=False)
                val_col = 'SHAP_MeanAbs_mean'
                dir_col = 'SHAP_MeanDir_mean'
            elif 'SHAP_MeanAbs' in sub.columns:
                sub = sub.sort_values('SHAP_MeanAbs', ascending=False)
                val_col = 'SHAP_MeanAbs'
                dir_col = 'SHAP_MeanDir'
            else:
                continue

            for rank_i, (_, r) in enumerate(sub.head(top_n).iterrows(), 1):
                rows.append({
                    'Age Group':       AGE_LABELS.get(ag, ag),
                    'AgeGroup':        ag,
                    'Sex':             sex_label,
                    'Rank':            rank_i,
                    'Feature':         r['Feature'],
                    'SHAP_MeanAbs':    round(r[val_col], 5),
                    'SHAP_MeanDir':    round(r[dir_col], 5) if dir_col in r else '',
                    'Direction':       'larger→lower risk' if float(r[dir_col]) < 0 else 'larger→higher risk' if dir_col in r else '',
                })

    return pd.DataFrame(rows)


# ---- D3: Jaccard overlap ----

def make_d3_overall(shap_m, shap_f, top_ns):
    """Jaccard between male and female top-N feature sets (overall, brain regions only)."""
    brain_m = shap_m[~shap_m['Feature'].isin(DEMO_FEATURES)]['Feature'].tolist()
    brain_f = shap_f[~shap_f['Feature'].isin(DEMO_FEATURES)]['Feature'].tolist()

    rows = []
    for n in top_ns:
        top_m = set(brain_m[:n])
        top_f = set(brain_f[:n])
        j = jaccard(top_m, top_f)
        overlap = top_m & top_f
        rows.append({
            'Level':         'Overall',
            'Top_N':          n,
            'Jaccard':        round(j, 4),
            'N_shared':       len(overlap),
            'N_male_only':    len(top_m - top_f),
            'N_female_only':  len(top_f - top_m),
            'Shared_features': '; '.join(sorted(overlap)),
        })
    return pd.DataFrame(rows)


def make_d3_by_age(shap_by_age_m, shap_by_age_f, top_ns, crash='AccidentAll'):
    """Jaccard between male and female top-N features per age group."""
    rows = []
    for ag in AGE_GROUPS:
        for n in top_ns:
            def get_top(df, ag, crash, n):
                if 'Accident' in df.columns:
                    sub = df[(df['AgeGroup'] == ag) & (df['Accident'] == crash)]
                else:
                    sub = df[df['AgeGroup'] == ag]
                sub = sub[~sub['Feature'].isin(DEMO_FEATURES)]
                if 'SHAP_MeanAbs_mean' in sub.columns:
                    sub = sub.sort_values('SHAP_MeanAbs_mean', ascending=False)
                elif 'SHAP_MeanAbs' in sub.columns:
                    sub = sub.sort_values('SHAP_MeanAbs', ascending=False)
                return sub['Feature'].head(n).tolist()

            top_m = get_top(shap_by_age_m, ag, crash, n)
            top_f = get_top(shap_by_age_f, ag, crash, n)

            if not top_m or not top_f:
                continue

            j = jaccard(top_m, top_f)
            overlap = set(top_m) & set(top_f)
            rows.append({
                'Age Group':      AGE_LABELS.get(ag, ag),
                'Top_N':           n,
                'Jaccard':         round(j, 4),
                'N_shared':        len(overlap),
                'N_male_only':     len(set(top_m) - set(top_f)),
                'N_female_only':   len(set(top_f) - set(top_m)),
                'Shared_features': '; '.join(sorted(overlap)),
            })

    return pd.DataFrame(rows)


# ---- D4: Direction consistency ----

def make_d4(shap_m, shap_f):
    """
    For each brain region present in both male and female rankings:
    check whether SHAP direction is consistent (same sign of MeanDir).
    """
    m = shap_m[~shap_m['Feature'].isin(DEMO_FEATURES)][['Feature', 'SHAP_MeanAbs_mean', 'SHAP_MeanDir_mean']].copy()
    f = shap_f[~shap_f['Feature'].isin(DEMO_FEATURES)][['Feature', 'SHAP_MeanAbs_mean', 'SHAP_MeanDir_mean']].copy()

    merged = m.merge(f, on='Feature', suffixes=('_male', '_female'), how='outer')
    merged['Dir_male']   = merged['SHAP_MeanDir_mean_male'].apply(
        lambda x: 'protective' if x < 0 else 'risk-increasing' if x > 0 else 'zero')
    merged['Dir_female'] = merged['SHAP_MeanDir_mean_female'].apply(
        lambda x: 'protective' if x < 0 else 'risk-increasing' if x > 0 else 'zero')
    merged['Direction_consistent'] = merged['Dir_male'] == merged['Dir_female']
    merged['Both_available'] = merged['SHAP_MeanAbs_mean_male'].notna() & merged['SHAP_MeanAbs_mean_female'].notna()

    merged = merged.sort_values('SHAP_MeanAbs_mean_male', ascending=False, na_position='last')

    cols = ['Feature', 'SHAP_MeanAbs_mean_male', 'SHAP_MeanDir_mean_male',
            'Dir_male', 'SHAP_MeanAbs_mean_male', 'SHAP_MeanDir_mean_female',
            'Dir_female', 'Direction_consistent', 'Both_available']

    out = merged[['Feature', 'SHAP_MeanAbs_mean_male', 'SHAP_MeanDir_mean_male',
                  'Dir_male', 'SHAP_MeanAbs_mean_female', 'SHAP_MeanDir_mean_female',
                  'Dir_female', 'Direction_consistent', 'Both_available']].copy()
    out.columns = ['Feature', 'Male_MeanAbs', 'Male_MeanDir', 'Male_Dir',
                   'Female_MeanAbs', 'Female_MeanDir', 'Female_Dir',
                   'Direction_consistent', 'Both_available']

    for c in ['Male_MeanAbs', 'Male_MeanDir', 'Female_MeanAbs', 'Female_MeanDir']:
        out[c] = out[c].round(5)

    return out


def write_overlap_summary(d3_overall, d3_age, shap_m, shap_f, out_path):
    """Write a human-readable text summary of overlap findings."""
    brain_m = shap_m[~shap_m['Feature'].isin(DEMO_FEATURES)]['Feature'].tolist()
    brain_f = shap_f[~shap_f['Feature'].isin(DEMO_FEATURES)]['Feature'].tolist()

    lines = [
        "SHAP Feature Overlap: Male vs Female",
        "=" * 60,
        "",
        "OVERALL TOP-15 BRAIN REGIONS",
        "-" * 40,
        f"  Male top-15: {', '.join(brain_m[:15])}",
        "",
        f"  Female top-15: {', '.join(brain_f[:15])}",
        "",
    ]

    for n in [10, 15]:
        shared = sorted(set(brain_m[:n]) & set(brain_f[:n]))
        m_only = sorted(set(brain_m[:n]) - set(brain_f[:n]))
        f_only = sorted(set(brain_f[:n]) - set(brain_m[:n]))
        j = jaccard(brain_m[:n], brain_f[:n])
        lines += [
            f"Top-{n} Jaccard = {j:.4f} ({len(shared)} shared / {n} total)",
            f"  Shared ({len(shared)}): {', '.join(shared)}",
            f"  Male-only ({len(m_only)}): {', '.join(m_only)}",
            f"  Female-only ({len(f_only)}): {', '.join(f_only)}",
            "",
        ]

    if not d3_age.empty:
        lines += ["", "BY AGE GROUP (Top-10 Jaccard)", "-" * 40]
        for _, r in d3_age[d3_age['Top_N'] == 10].iterrows():
            lines.append(f"  {r['Age Group']}: J={r['Jaccard']:.4f} ({r['N_shared']} shared)")

    with open(out_path, 'w', encoding='utf-8') as f_out:
        f_out.write('\n'.join(lines))


def main():
    args = parse_args()

    base_m  = args.male_dir   or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_male',   'rfecv-shap')
    base_f  = args.female_dir or os.path.join(SCRIPT_DIR, 'output', DEFAULT_STAMP, 'sex_female', 'rfecv-shap')
    stamp   = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, 'postprocessed', stamp, 'shap_analysis')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('  SHAP Analysis: Feature Rankings and Sex Overlap')
    print(f'  Output: {out_dir}')
    print('=' * 60)

    print('\n[1/6] Loading overall SHAP files...')
    shap_m = load_overall_shap(base_m)
    shap_f = load_overall_shap(base_f)
    print(f'  Male: {len(shap_m)} features; Female: {len(shap_f)} features')

    print('[2/6] Loading age-stratified SHAP files...')
    shap_age_m = load_age_shap(base_m)
    shap_age_f = load_age_shap(base_f)

    print('[3/6] D1: Top 15 brain regions per sex (overall)...')
    d1 = make_d1(shap_m, shap_f, top_n=15)
    d1.to_csv(os.path.join(out_dir, 'SHAP_Top15_MaleFemale_Overall.csv'), index=False, encoding='utf-8-sig')

    print('[4/6] D2: Top 10 per sex x age group...')
    d2 = make_d2(shap_age_m, shap_age_f, top_n=10)
    d2.to_csv(os.path.join(out_dir, 'SHAP_Top10_ByAge_MaleFemale.csv'), index=False, encoding='utf-8-sig')

    print('[5/6] D3: Jaccard overlap...')
    d3_overall = make_d3_overall(shap_m, shap_f, args.top_n)
    d3_overall.to_csv(os.path.join(out_dir, 'SHAP_Jaccard_SexOverall.csv'), index=False, encoding='utf-8-sig')
    d3_age = make_d3_by_age(shap_age_m, shap_age_f, args.top_n)
    d3_age.to_csv(os.path.join(out_dir, 'SHAP_Jaccard_SexByAge.csv'), index=False, encoding='utf-8-sig')

    print('[6/6] D4: Direction consistency...')
    d4 = make_d4(shap_m, shap_f)
    d4.to_csv(os.path.join(out_dir, 'SHAP_DirectionConsistency_MaleFemale.csv'), index=False, encoding='utf-8-sig')

    write_overlap_summary(d3_overall, d3_age, shap_m, shap_f,
                          os.path.join(out_dir, 'SHAP_SharedRegions_MaleFemale.txt'))

    # Print key results
    print('\n--- D3: Jaccard Overlap (overall) ---')
    print(d3_overall[['Top_N', 'Jaccard', 'N_shared', 'N_male_only', 'N_female_only']].to_string(index=False))

    consistent = d4[d4['Both_available'] & d4['Direction_consistent']]
    print(f'\n--- D4: Direction Consistency ---')
    print(f'  {len(consistent)}/{d4["Both_available"].sum()} features have consistent direction across sexes')
    inconsistent = d4[d4['Both_available'] & ~d4['Direction_consistent']]
    if not inconsistent.empty:
        print('  Inconsistent features:')
        for _, r in inconsistent.iterrows():
            print(f'    {r["Feature"]}: Male={r["Male_Dir"]}, Female={r["Female_Dir"]}')

    print(f'\n  All outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
