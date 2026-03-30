# -*- coding: utf-8 -*-
"""
generate_calibration_dca_figures.py
===================================
Regenerate calibration plots and DCA curves from 100-bootstrap combined data.
Outputs calibration and DCA figures to figures/ directory.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)

# Author's run timestamp — override with --stamp argument if your run has a different timestamp
DEFAULT_STAMP = "20260301_1942"

def parse_args():
    p = argparse.ArgumentParser(description="Generate calibration and DCA figures")
    p.add_argument('--stamp', default=DEFAULT_STAMP,
                   help=f'Pipeline run timestamp (default: {DEFAULT_STAMP})')
    return p.parse_args()

_args  = parse_args()
STAMP   = _args.stamp
BASE    = os.path.join(REPO_ROOT, "output", STAMP, "sex_all", "rfecv-shap")
OUT_DIR = os.path.join(REPO_ROOT, "output", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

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
COLORS = ['#E69F00', '#56B4E9', '#009E73', '#D55E00', '#CC79A7']
AGE_GROUPS = ['30-40', '40-50', '50-60', '60-70']
AGE_LABELS = {'30-40': '30-39', '40-50': '40-49', '50-60': '50-59', '60-70': '60-69'}


def load_predictions():
    """Load pooled predictions_test."""
    pred_file = glob.glob(os.path.join(BASE, 'metrics', 'predictions_test_*.csv'))
    if not pred_file:
        print("ERROR: predictions_test not found")
        return None
    print(f"Loading predictions from {pred_file[0]}...")
    return pd.read_csv(pred_file[0], encoding='utf-8-sig')


def fig_calibration():
    """Calibration plots: one panel per age group for All.Tct."""
    preds = load_predictions()
    if preds is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(180/25.4, 160/25.4))
    axes = axes.ravel()

    for i, (ag, color) in enumerate(zip(AGE_GROUPS, COLORS)):
        ax = axes[i]
        sub = preds[(preds['AgeGroup'] == ag) & (preds['Accident'] == 'AccidentAll')]
        if sub.empty:
            ax.set_title(f'{AGE_LABELS[ag]}: no data')
            continue

        y_true = sub['y_true'].values
        p_hat = sub['p_hat'].values

        # Calibration curve
        n_bins = 10
        prob_true, prob_pred = calibration_curve(y_true, p_hat, n_bins=n_bins, strategy='uniform')

        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5, label='Perfect')
        ax.plot(prob_pred, prob_true, 'o-', color=color, linewidth=1.5, markersize=4,
                label=f'{AGE_LABELS[ag]}')

        # Histogram
        ax2 = ax.twinx()
        ax2.hist(p_hat, bins=30, alpha=0.15, color=color, range=(0, 1))
        ax2.set_ylabel('Count', fontsize=7, color='grey')
        ax2.tick_params(axis='y', labelsize=6, colors='grey')

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.1)
        ax.set_xlabel('Predicted probability')
        ax.set_ylabel('Observed frequency')
        ax.set_title(f'{AGE_LABELS[ag]} (n={len(sub):,})')
        ax.legend(loc='upper left', fontsize=7)

    plt.suptitle('Calibration plots: All.Tct (100 bootstraps, pooled predictions)', fontsize=10, y=1.01)
    plt.tight_layout()

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'Calibration_Plots.{fmt}'))
    plt.close(fig)
    print('  Saved: Calibration_Plots')


def fig_dca():
    """DCA curves: one panel per age group for All.Tct."""
    fig, axes = plt.subplots(2, 2, figsize=(180/25.4, 160/25.4))
    axes = axes.ravel()

    for i, (ag, color) in enumerate(zip(AGE_GROUPS, COLORS)):
        ax = axes[i]

        # Find DCA curve file
        pattern = os.path.join(BASE, 'dca', f'dca_curve_{ag}_AccidentAll_*.csv')
        files = glob.glob(pattern)
        if not files:
            ax.set_title(f'{AGE_LABELS[ag]}: no DCA data')
            continue

        dca = pd.read_csv(sorted(files)[-1])

        ax.plot(dca['threshold'], dca['NB_model'], '-', color=color, linewidth=1.5,
                label='Model')
        ax.plot(dca['threshold'], dca['NB_all'], '--', color='grey', linewidth=1,
                label='Treat all', alpha=0.7)
        ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-', alpha=0.3, label='Treat none')

        ax.set_xlim(0, 0.5)
        ax.set_xlabel('Decision threshold')
        ax.set_ylabel('Net benefit')
        ax.set_title(f'{AGE_LABELS[ag]}')
        ax.legend(loc='upper right', fontsize=7)

    plt.suptitle('Decision curve analysis: All.Tct (100 bootstraps)', fontsize=10, y=1.01)
    plt.tight_layout()

    for fmt in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT_DIR, f'DCA_Curves.{fmt}'))
    plt.close(fig)
    print('  Saved: DCA_Curves')


if __name__ == '__main__':
    print('Regenerating calibration and DCA figures from 100-bootstrap data...')
    print(f'Source: {BASE}')
    print(f'Output: {OUT_DIR}\n')

    fig_calibration()
    fig_dca()

    print(f'\nDone.')
