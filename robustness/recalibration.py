"""
07_calibration_recalibration.py
Post-hoc recalibration of RF predicted probabilities using Platt scaling
(logistic) and isotonic regression, then re-evaluate calibration metrics.

Input:  Per-bootstrap predictions from the main pipeline output
        (run_metrics CSV for summary; raw predictions if available)
Output: scripts/output/recalibration_results.csv
        scripts/output/recalibration_plot.png
"""
import pandas as pd
import numpy as np
import os
import sys
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root

# Calibration data from summary_tables/ (public repo canonical path)
COMBINED_DIR = os.path.join(BASE_DIR, 'output', 'summary_tables')
CALIBRATION_CSV = os.path.join(COMBINED_DIR, 'Combined_Calibration.csv')

OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

# Data file for re-running predictions
DATA_FILE = os.path.join(BASE_DIR, 'data', 'neuro_crash_features.xlsx')

AGE_BINS = [(30, 40), (40, 50), (50, 60), (60, 70)]
AGE_LABELS = ['30-39', '40-49', '50-59', '60-69']


def load_data():
    """Load the main dataset."""
    df = pd.read_excel(DATA_FILE)
    exclude_cols = ['ID', 'Accident16', 'Accident17']
    accident_cols = [c for c in df.columns if c.startswith('Accident')]
    accident_cols = [c for c in accident_cols if c not in exclude_cols]
    demo_cols = ['Age', 'Sex', 'AvgDriveKM']
    gm_cols = [c for c in df.columns if c not in demo_cols + accident_cols + exclude_cols + ['ID']]
    return df, gm_cols, demo_cols, accident_cols


def run_recalibration_simulation(n_bootstraps=20):
    """
    For each age group, run the RF pipeline once, then apply Platt scaling
    and isotonic regression on a held-out calibration set (3-way split:
    train/calibrate/test).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from imblearn.over_sampling import SMOTE

    df, gm_cols, demo_cols, accident_cols = load_data()
    feature_cols = demo_cols + gm_cols

    rows = []

    for (lo, hi), label in zip(AGE_BINS, AGE_LABELS):
        print(f"\n--- Age group {label} ---")
        sub = df[(df['Age'] >= lo) & (df['Age'] < hi)].copy()
        y = sub['AccidentAll'].values
        X = sub[feature_cols].values

        brier_orig_list = []
        brier_platt_list = []
        brier_iso_list = []

        for boot_i in range(n_bootstraps):
            seed = 42 + boot_i

            # 3-way split: 60% train, 15% calibrate, 25% test
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=0.25, random_state=seed, stratify=y
            )
            X_train, X_cal, y_train, y_cal = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=seed, stratify=y_temp
            )

            # Impute + scale
            imputer = SimpleImputer(strategy='median')
            X_train = imputer.fit_transform(X_train)
            X_cal = imputer.transform(X_cal)
            X_test = imputer.transform(X_test)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_cal = scaler.transform(X_cal)
            X_test = scaler.transform(X_test)

            # SMOTE on training set only
            minority_count = int(y_train.sum())
            if minority_count < 2:
                continue
            k = min(5, minority_count - 1)
            smote = SMOTE(k_neighbors=k, random_state=seed)
            X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

            # Train RF
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=5,
                class_weight='balanced', random_state=seed, n_jobs=-1
            )
            rf.fit(X_train_sm, y_train_sm)

            # Original probabilities on test set
            y_prob_orig = rf.predict_proba(X_test)[:, 1]
            brier_orig = brier_score_loss(y_test, y_prob_orig)

            # Platt scaling (logistic on calibration set)
            y_prob_cal = rf.predict_proba(X_cal)[:, 1].reshape(-1, 1)
            platt = LogisticRegression(random_state=seed)
            platt.fit(y_prob_cal, y_cal)
            y_prob_platt = platt.predict_proba(
                rf.predict_proba(X_test)[:, 1].reshape(-1, 1)
            )[:, 1]
            brier_platt = brier_score_loss(y_test, y_prob_platt)

            # Isotonic regression on calibration set
            iso = IsotonicRegression(out_of_bounds='clip')
            iso.fit(rf.predict_proba(X_cal)[:, 1], y_cal)
            y_prob_iso = iso.predict(y_prob_orig)
            brier_iso = brier_score_loss(y_test, y_prob_iso)

            brier_orig_list.append(brier_orig)
            brier_platt_list.append(brier_platt)
            brier_iso_list.append(brier_iso)

            if boot_i == 0:
                print(f"  Boot {boot_i}: Brier orig={brier_orig:.4f}, "
                      f"Platt={brier_platt:.4f}, Iso={brier_iso:.4f}")

        if brier_orig_list:
            rows.append({
                'Age Group': label,
                'Brier_Original': f"{np.mean(brier_orig_list):.4f} +/- {np.std(brier_orig_list):.4f}",
                'Brier_Platt': f"{np.mean(brier_platt_list):.4f} +/- {np.std(brier_platt_list):.4f}",
                'Brier_Isotonic': f"{np.mean(brier_iso_list):.4f} +/- {np.std(brier_iso_list):.4f}",
                'Delta_Platt': f"{np.mean(brier_orig_list) - np.mean(brier_platt_list):.4f}",
                'Delta_Isotonic': f"{np.mean(brier_orig_list) - np.mean(brier_iso_list):.4f}",
                'N_boots': len(brier_orig_list),
            })
            print(f"  Mean Brier: orig={np.mean(brier_orig_list):.4f}, "
                  f"Platt={np.mean(brier_platt_list):.4f}, "
                  f"Iso={np.mean(brier_iso_list):.4f}")

    results = pd.DataFrame(rows)
    outpath = os.path.join(OUT_DIR, 'recalibration_results.csv')
    results.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {outpath}")
    print(results.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(AGE_LABELS))
    width = 0.25
    orig_means = [float(r['Brier_Original'].split(' +/- ')[0]) for _, r in results.iterrows()]
    platt_means = [float(r['Brier_Platt'].split(' +/- ')[0]) for _, r in results.iterrows()]
    iso_means = [float(r['Brier_Isotonic'].split(' +/- ')[0]) for _, r in results.iterrows()]

    ax.bar(x - width, orig_means, width, label='Original', color='#E69F00')
    ax.bar(x, platt_means, width, label='Platt scaling', color='#56B4E9')
    ax.bar(x + width, iso_means, width, label='Isotonic', color='#009E73')
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Brier Score (lower = better)')
    ax.set_title('Effect of Post-hoc Recalibration on Brier Score')
    ax.set_xticks(x)
    ax.set_xticklabels(AGE_LABELS)
    ax.legend()
    ax.set_ylim(0, max(orig_means) * 1.3)
    plt.tight_layout()
    figpath = os.path.join(OUT_DIR, 'recalibration_plot.png')
    plt.savefig(figpath, dpi=300)
    print(f"Saved: {figpath}")
    plt.close()


def main():
    run_recalibration_simulation(n_bootstraps=20)


if __name__ == '__main__':
    main()
