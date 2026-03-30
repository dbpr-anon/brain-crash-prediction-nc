"""
04_leave_one_age_out.py
Leave-one-age-group-out cross-validation: train on 3 age groups, test on
the held-out 4th group. Tests whether brain-crash relationships generalise
across age strata.

Input:  neuro_crash_features.xlsx
Output: scripts/output/leave_one_age_out_results.csv
        scripts/output/leave_one_age_out_summary.txt
"""
import pandas as pd
import numpy as np
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root
DATA_FILE = os.path.join(BASE_DIR, 'data', 'neuro_crash_features.xlsx')
RF_CSV = os.path.join(
    BASE_DIR, 'output', 'summary_tables', 'Combined_Overall_Performance.csv'
)
OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

AGE_BINS = [(30, 40), (40, 50), (50, 60), (60, 70)]
AGE_LABELS = ['30-39', '40-49', '50-59', '60-69']
EXCLUDE_COLS = ['ID', 'Accident16', 'Accident17']
DEMO_COLS = ['Age', 'Sex', 'AvgDriveKM']


def load_data():
    """Load dataset."""
    df = pd.read_excel(DATA_FILE)
    accident_cols = [c for c in df.columns if c.startswith('Accident')
                     and c not in EXCLUDE_COLS]
    gm_cols = [c for c in df.columns
               if c not in DEMO_COLS + accident_cols + EXCLUDE_COLS + ['ID']]
    return df, gm_cols, accident_cols


def main():
    df, gm_cols, accident_cols = load_data()
    feature_cols = DEMO_COLS + gm_cols

    print("=" * 60)
    print("Leave-One-Age-Group-Out Cross-Validation")
    print("=" * 60)

    # Assign age group labels
    df['AgeGroup'] = pd.cut(
        df['Age'], bins=[30, 40, 50, 60, 70], right=False,
        labels=AGE_LABELS
    )

    rows = []
    n_bootstraps = 20  # per LOAO fold

    for held_out_label in AGE_LABELS:
        print(f"\n--- Held out: {held_out_label} ---")

        test_mask = df['AgeGroup'] == held_out_label
        train_mask = ~test_mask

        X_test_full = df.loc[test_mask, feature_cols].values
        y_test = df.loc[test_mask, 'AccidentAll'].values
        X_train_full = df.loc[train_mask, feature_cols].values
        y_train_full = df.loc[train_mask, 'AccidentAll'].values

        n_train = len(y_train_full)
        n_test = len(y_test)
        n_pos_train = int(y_train_full.sum())
        n_pos_test = int(y_test.sum())

        print(f"  Train: n={n_train}, crash+={n_pos_train}")
        print(f"  Test:  n={n_test}, crash+={n_pos_test}")

        boot_results = []
        for boot_i in range(n_bootstraps):
            seed = 42 + boot_i

            # Bootstrap sample from training data (with replacement)
            rng = np.random.RandomState(seed)
            boot_idx = rng.choice(n_train, size=n_train, replace=True)
            X_train = X_train_full[boot_idx]
            y_train = y_train_full[boot_idx]

            # Impute + scale
            imputer = SimpleImputer(strategy='median')
            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test_full)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            # SMOTE
            minority_count = int(y_train.sum())
            if minority_count < 2:
                continue
            k = min(5, minority_count - 1)
            smote = SMOTE(k_neighbors=k, random_state=seed)
            X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

            # RF
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=5,
                class_weight='balanced', random_state=seed, n_jobs=-1
            )
            rf.fit(X_train_sm, y_train_sm)

            y_prob = rf.predict_proba(X_test)[:, 1]
            y_pred = rf.predict(X_test)

            boot_results.append({
                'ROC-AUC': roc_auc_score(y_test, y_prob),
                'PR-AUC': average_precision_score(y_test, y_prob),
                'F1': f1_score(y_test, y_pred),
            })

        if boot_results:
            bdf = pd.DataFrame(boot_results)
            train_groups = [l for l in AGE_LABELS if l != held_out_label]
            rows.append({
                'Held-out Group': held_out_label,
                'Training Groups': ', '.join(train_groups),
                'N_train': n_train,
                'N_test': n_test,
                'N_pos_test': n_pos_test,
                'ROC-AUC': f"{bdf['ROC-AUC'].mean():.3f} +/- {bdf['ROC-AUC'].std():.3f}",
                'PR-AUC': f"{bdf['PR-AUC'].mean():.3f} +/- {bdf['PR-AUC'].std():.3f}",
                'F1': f"{bdf['F1'].mean():.3f} +/- {bdf['F1'].std():.3f}",
                'N_boots': len(boot_results),
            })
            print(f"  ROC-AUC: {bdf['ROC-AUC'].mean():.3f} +/- {bdf['ROC-AUC'].std():.3f}")
            print(f"  PR-AUC:  {bdf['PR-AUC'].mean():.3f} +/- {bdf['PR-AUC'].std():.3f}")

    results = pd.DataFrame(rows)
    outpath = os.path.join(OUT_DIR, 'leave_one_age_out_results.csv')
    results.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {outpath}")
    print(results.to_string(index=False))

    # Compare with within-age-group results
    if os.path.exists(RF_CSV):
        rf_df = pd.read_csv(RF_CSV, encoding='utf-8-sig')
        print("\n=== Comparison: LOAO vs Within-Age-Group ===")
        print(f"{'Age Group':<12} {'Within ROC-AUC':<20} {'LOAO ROC-AUC':<20} {'Delta':<10}")
        print("-" * 62)
        for _, row in results.iterrows():
            age = row['Held-out Group']
            rf_row = rf_df[rf_df['Age Group'] == age]
            if rf_row.empty:
                continue
            rf_row = rf_row.iloc[0]
            loao_roc = float(row['ROC-AUC'].split(' +/- ')[0])
            within_roc_str = str(rf_row['ROC-AUC']).replace('±', '+/-')
            within_roc = float(within_roc_str.split('+/-')[0].strip())
            delta = loao_roc - within_roc
            print(f"{age:<12} {within_roc:.3f}{'':>14} {loao_roc:.3f}{'':>14} {delta:+.3f}")

    # Summary report
    summary_path = os.path.join(OUT_DIR, 'leave_one_age_out_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Leave-One-Age-Group-Out Cross-Validation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("Design: Train on 3 age groups, test on held-out 4th group.\n")
        f.write("Purpose: Test whether brain-crash relationships generalise\n")
        f.write("across age strata (cross-age-group transferability).\n\n")
        f.write("Interpretation:\n")
        f.write("- If LOAO performance is comparable to within-group,\n")
        f.write("  the brain-crash signal is age-general.\n")
        f.write("- If LOAO is substantially lower, the signal is\n")
        f.write("  age-specific (supporting age-stratified models).\n\n")
        f.write(results.to_string(index=False))
    print(f"Saved: {summary_path}")


if __name__ == '__main__':
    main()
