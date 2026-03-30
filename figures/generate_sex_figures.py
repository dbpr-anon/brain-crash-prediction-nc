# -*- coding: utf-8 -*-
"""
generate_sex_stratified_figures.py
==================================
Creates publication-quality figures for sex-stratified analysis.
Outputs to output/{timestamp}/postprocessed/figures/

Figures:
  1. ROC-AUC comparison bar chart (Male/Female/Combined × 5 age groups)
  2. PR-AUC comparison bar chart  (same layout)
  3. PR-AUC age decline line plot  (3 lines with CI bands)
  4. SHAP predictor overlap heatmap (Male vs Female top features)
  5. Three-way performance radar/summary
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- Paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)

# Author's run timestamp — override with --stamp argument if your run has a different timestamp
DEFAULT_STAMP = "20260301_1942"

def parse_args():
    p = argparse.ArgumentParser(description="Generate sex-stratified figures")
    p.add_argument('--stamp', default=DEFAULT_STAMP,
                   help=f'Pipeline run timestamp (default: {DEFAULT_STAMP})')
    return p.parse_args()

_args = parse_args()
STAMP   = _args.stamp
BASE_M  = os.path.join(REPO_ROOT, "output", STAMP, "sex_male", "rfecv-shap")
BASE_F  = os.path.join(REPO_ROOT, "output", STAMP, "sex_female", "rfecv-shap")
BASE_C  = os.path.join(REPO_ROOT, "output", STAMP, "sex_all", "rfecv-shap")
OUT_DIR = os.path.join(REPO_ROOT, "output", STAMP, "postprocessed", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# --- NC style ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Okabe-Ito palette
MALE_COLOR = '#0072B2'    # blue
FEMALE_COLOR = '#D55E00'  # vermilion
COMBINED_COLOR = '#009E73' # green


def load_table2(base_dir):
    path = os.path.join(base_dir, 'tables', 'Table2_overall_performance.csv')
    return pd.read_csv(path, encoding='utf-8-sig')


def parse_mean_sd(val):
    """Parse '0.870 ± 0.044' or '0.747 +/- 0.086' into (mean, sd)."""
    val = str(val)
    for sep in ['±', '+/-', '+-']:
        if sep in val:
            parts = val.split(sep)
            return float(parts[0].strip()), float(parts[1].strip())
    return float(val), 0.0


def fig1_rocauc_bar():
    """Bar chart: ROC-AUC by sex and age group."""
    t2_m = load_table2(BASE_M)
    t2_f = load_table2(BASE_F)
    t2_c = load_table2(BASE_C)

    age_groups = ['30-39', '40-49', '50-59', '60-69', '30-69']
    x = np.arange(len(age_groups))
    w = 0.25

    fig, ax = plt.subplots(figsize=(180/25.4, 90/25.4))  # 180mm wide

    for i, (t2, color, label) in enumerate([
        (t2_m, MALE_COLOR, 'Male'),
        (t2_f, FEMALE_COLOR, 'Female'),
        (t2_c, COMBINED_COLOR, 'Combined'),
    ]):
        means, sds = [], []
        for ag in age_groups:
            row = t2[t2['Age Group'] == ag]
            if not row.empty:
                m, s = parse_mean_sd(row.iloc[0]['ROC-AUC'])
                means.append(m)
                sds.append(s)
            else:
                means.append(0)
                sds.append(0)
        ax.bar(x + (i - 1) * w, means, w, yerr=sds, label=label,
               color=color, alpha=0.85, capsize=3, edgecolor='white', linewidth=0.5)

    ax.set_ylabel('ROC-AUC')
    ax.set_xticks(x)
    ax.set_xticklabels(age_groups)
    ax.set_xlabel('Age group')
    ax.set_ylim(0.6, 1.0)
    ax.legend(loc='lower left', framealpha=0.9)
    ax.axhline(y=0.5, color='grey', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.set_title('(a) ROC-AUC by sex and age group (All.Tct, 100 bootstraps)')

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Fig_ROC_AUC_SexComparison.{fmt}'))
    plt.close(fig)
    print('  Saved: Fig_ROC_AUC_SexComparison')


def fig2_prauc_bar():
    """Bar chart: PR-AUC by sex and age group."""
    t2_m = load_table2(BASE_M)
    t2_f = load_table2(BASE_F)
    t2_c = load_table2(BASE_C)

    age_groups = ['30-39', '40-49', '50-59', '60-69', '30-69']
    x = np.arange(len(age_groups))
    w = 0.25

    fig, ax = plt.subplots(figsize=(180/25.4, 90/25.4))

    for i, (t2, color, label) in enumerate([
        (t2_m, MALE_COLOR, 'Male'),
        (t2_f, FEMALE_COLOR, 'Female'),
        (t2_c, COMBINED_COLOR, 'Combined'),
    ]):
        means, sds = [], []
        for ag in age_groups:
            row = t2[t2['Age Group'] == ag]
            if not row.empty:
                m, s = parse_mean_sd(row.iloc[0]['PR-AUC'])
                means.append(m)
                sds.append(s)
            else:
                means.append(0)
                sds.append(0)
        ax.bar(x + (i - 1) * w, means, w, yerr=sds, label=label,
               color=color, alpha=0.85, capsize=3, edgecolor='white', linewidth=0.5)

    ax.set_ylabel('PR-AUC')
    ax.set_xticks(x)
    ax.set_xticklabels(age_groups)
    ax.set_xlabel('Age group')
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_title('(b) PR-AUC by sex and age group (All.Tct, 100 bootstraps)')

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Fig_PR_AUC_SexComparison.{fmt}'))
    plt.close(fig)
    print('  Saved: Fig_PR_AUC_SexComparison')


def fig3_prauc_decline():
    """Line plot: PR-AUC decline with age, three lines (M/F/C)."""
    t2_m = load_table2(BASE_M)
    t2_f = load_table2(BASE_F)
    t2_c = load_table2(BASE_C)

    age_groups = ['30-39', '40-49', '50-59', '60-69']  # exclude pooled
    x = np.arange(len(age_groups))

    fig, ax = plt.subplots(figsize=(88/25.4, 80/25.4))  # single column

    for t2, color, label, marker in [
        (t2_m, MALE_COLOR, 'Male', 'o'),
        (t2_f, FEMALE_COLOR, 'Female', 's'),
        (t2_c, COMBINED_COLOR, 'Combined', 'D'),
    ]:
        means, sds = [], []
        for ag in age_groups:
            row = t2[t2['Age Group'] == ag]
            if not row.empty:
                m, s = parse_mean_sd(row.iloc[0]['PR-AUC'])
                means.append(m)
                sds.append(s)
        means = np.array(means)
        sds = np.array(sds)
        ax.plot(x, means, marker=marker, color=color, label=label, linewidth=1.5, markersize=5)
        ax.fill_between(x, means - sds, means + sds, alpha=0.15, color=color)

    ax.set_ylabel('PR-AUC (mean ± s.d.)')
    ax.set_xticks(x)
    ax.set_xticklabels(age_groups)
    ax.set_xlabel('Age group')
    ax.set_ylim(0.4, 0.9)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)
    ax.set_title('PR-AUC decline with age')

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Fig_PR_AUC_Decline.{fmt}'))
    plt.close(fig)
    print('  Saved: Fig_PR_AUC_Decline')


def fig4_shap_overlap():
    """Heatmap: top features by SHAP, comparing Male vs Female."""
    shap_m = pd.read_csv(os.path.join(BASE_M, 'shap', f'shap_overall_summary_{STAMP}.csv'),
                         encoding='utf-8-sig')
    shap_f = pd.read_csv(os.path.join(BASE_F, 'shap', f'shap_overall_summary_{STAMP}.csv'),
                         encoding='utf-8-sig')

    # Exclude demographics
    for df in [shap_m, shap_f]:
        df.drop(df[df['Feature'].isin(['Age', 'AvgDriveKM', 'Sex'])].index, inplace=True)

    top_n = 15
    top_m = set(shap_m.nlargest(top_n, 'SHAP_MeanAbs_mean')['Feature'].values)
    top_f = set(shap_f.nlargest(top_n, 'SHAP_MeanAbs_mean')['Feature'].values)

    all_features = sorted(top_m | top_f)

    # Build data matrix
    data = []
    for feat in all_features:
        row_m = shap_m[shap_m['Feature'] == feat]
        row_f = shap_f[shap_f['Feature'] == feat]
        m_val = float(row_m['SHAP_MeanAbs_mean'].values[0]) if not row_m.empty else 0
        f_val = float(row_f['SHAP_MeanAbs_mean'].values[0]) if not row_f.empty else 0
        in_m = feat in top_m
        in_f = feat in top_f
        data.append({
            'Feature': feat,
            'Male SHAP': m_val,
            'Female SHAP': f_val,
            'Category': 'Both' if (in_m and in_f) else ('Male only' if in_m else 'Female only'),
        })

    df = pd.DataFrame(data).sort_values('Male SHAP', ascending=True)

    fig, ax = plt.subplots(figsize=(180/25.4, 140/25.4))

    y = np.arange(len(df))
    h = 0.35

    cat_colors = {'Both': '#555555', 'Male only': MALE_COLOR, 'Female only': FEMALE_COLOR}

    ax.barh(y + h/2, df['Male SHAP'].values, h, color=MALE_COLOR, alpha=0.8, label='Male')
    ax.barh(y - h/2, df['Female SHAP'].values, h, color=FEMALE_COLOR, alpha=0.8, label='Female')

    # Add category markers
    for i, (_, row) in enumerate(df.iterrows()):
        marker_color = cat_colors[row['Category']]
        ax.plot(-0.001, y[i], 's', color=marker_color, markersize=6, clip_on=False)

    ax.set_yticks(y)
    ax.set_yticklabels(df['Feature'].values, fontsize=7)
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title('Top 15 SHAP predictors: Male vs Female')

    # Legend
    handles = [
        Patch(facecolor=MALE_COLOR, alpha=0.8, label='Male'),
        Patch(facecolor=FEMALE_COLOR, alpha=0.8, label='Female'),
        Patch(facecolor='#555555', label='In both top 15'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=7, framealpha=0.9)

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Fig_SHAP_SexOverlap.{fmt}'))
    plt.close(fig)
    print('  Saved: Fig_SHAP_SexOverlap')


def fig5_combined_panel():
    """Two-panel combined figure (ROC-AUC + PR-AUC bars side by side)."""
    t2_m = load_table2(BASE_M)
    t2_f = load_table2(BASE_F)
    t2_c = load_table2(BASE_C)

    age_groups = ['30-39', '40-49', '50-59', '60-69']  # exclude pooled for cleaner figure
    x = np.arange(len(age_groups))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180/25.4, 80/25.4))

    for ax, metric, title, ylim in [
        (ax1, 'ROC-AUC', '(a) ROC-AUC', (0.75, 0.95)),
        (ax2, 'PR-AUC', '(b) PR-AUC', (0.45, 0.85)),
    ]:
        for i, (t2, color, label) in enumerate([
            (t2_m, MALE_COLOR, 'Male'),
            (t2_f, FEMALE_COLOR, 'Female'),
            (t2_c, COMBINED_COLOR, 'Combined'),
        ]):
            means, sds = [], []
            for ag in age_groups:
                row = t2[t2['Age Group'] == ag]
                if not row.empty:
                    m, s = parse_mean_sd(row.iloc[0][metric])
                    means.append(m)
                    sds.append(s)
                else:
                    means.append(0)
                    sds.append(0)
            ax.bar(x + (i - 1) * w, means, w, yerr=sds, label=label,
                   color=color, alpha=0.85, capsize=2, edgecolor='white', linewidth=0.5)

        ax.set_ylabel(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(age_groups)
        ax.set_xlabel('Age group')
        ax.set_ylim(*ylim)
        ax.set_title(title)
        if ax == ax1:
            ax.legend(loc='lower left', fontsize=7, framealpha=0.9)

    fig.suptitle('Sex-stratified model performance (All.Tct, 100 bootstraps)', fontsize=10, y=1.02)
    plt.tight_layout()

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Fig_SexStratified_Panel.{fmt}'))
    plt.close(fig)
    print('  Saved: Fig_SexStratified_Panel')


if __name__ == '__main__':
    print('Generating sex-stratified figures...')
    print(f'Output: {OUT_DIR}\n')

    fig1_rocauc_bar()
    fig2_prauc_bar()
    fig3_prauc_decline()
    fig4_shap_overlap()
    fig5_combined_panel()

    print(f'\nAll figures saved to: {OUT_DIR}')
