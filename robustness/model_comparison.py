"""
05_model_comparison_table.py
Formal comparison of RF vs Logistic Regression (Model C from sensitivity)
on all metrics (ROC-AUC, PR-AUC, Accuracy, F1).

Input:  Sensitivity CSV + Combined overall performance CSV
Output: scripts/output/model_comparison_rf_vs_logistic.csv
"""
import pandas as pd
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root

SENSITIVITY_CSV = os.path.join(
    BASE_DIR, 'output', 'sensitivity',
    'Sensitivity_IncrementalROC.csv'
)
RF_CSV = os.path.join(
    BASE_DIR, 'output', 'summary_tables', 'Combined_Overall_Performance.csv'
)
OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    sens = pd.read_csv(SENSITIVITY_CSV, encoding='utf-8-sig')
    rf = pd.read_csv(RF_CSV, encoding='utf-8-sig')

    # Filter to All.Tct only, age-stratified (not pooled)
    sens_all = sens[sens['CrashLabel'] == 'All.Tct'].copy()
    sens_all = sens_all[sens_all['AgeLabel'] != '30-69']

    rows = []
    for _, s in sens_all.iterrows():
        age = s['AgeLabel']
        rf_row = rf[rf['Age Group'] == age]
        if rf_row.empty:
            continue
        rf_row = rf_row.iloc[0]

        rows.append({
            'Age Group': age,
            'Model': 'Logistic (demographics only)',
            'ROC-AUC': f"{s['ModelA_ROC_mean']:.3f} +/- {s['ModelA_ROC_sd']:.3f}",
            'PR-AUC': f"{s['ModelA_PR_mean']:.3f} +/- {s['ModelA_PR_sd']:.3f}",
        })
        rows.append({
            'Age Group': age,
            'Model': 'Logistic (demographics + TotalGM)',
            'ROC-AUC': f"{s['ModelB_ROC_mean']:.3f} +/- {s['ModelB_ROC_sd']:.3f}",
            'PR-AUC': f"{s['ModelB_PR_mean']:.3f} +/- {s['ModelB_PR_sd']:.3f}",
        })
        rows.append({
            'Age Group': age,
            'Model': 'Logistic (demographics + 100 regions)',
            'ROC-AUC': f"{s['ModelC_ROC_mean']:.3f} +/- {s['ModelC_ROC_sd']:.3f}",
            'PR-AUC': f"{s['ModelC_PR_mean']:.3f} +/- {s['ModelC_PR_sd']:.3f}",
        })
        # RF CSV has combined format "0.872 ± 0.035" or "0.731 +/- 0.068"
        roc_str = str(rf_row['ROC-AUC']).replace('±', '+/-')
        pr_str = str(rf_row['PR-AUC']).replace('±', '+/-')
        rows.append({
            'Age Group': age,
            'Model': 'Random Forest (full pipeline)',
            'ROC-AUC': roc_str.strip(),
            'PR-AUC': pr_str.strip(),
        })

    df = pd.DataFrame(rows)
    outpath = os.path.join(OUT_DIR, 'model_comparison_rf_vs_logistic.csv')
    df.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"Saved: {outpath}")
    print(df.to_string(index=False))

if __name__ == '__main__':
    main()
