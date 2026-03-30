"""
02_kfold_cv_no_replacement.py
Repeated stratified k-fold cross-validation (without replacement) as an
alternative to the bootstrap-with-replacement validation in the main pipeline.

Compares: 10x repeated 5-fold stratified CV vs original 100-bootstrap results.
This addresses potential concern about bootstrap optimism bias.

Input:  neuro_crash_features.xlsx
Output: scripts/output/kfold_cv_results.csv
        scripts/output/kfold_vs_bootstrap_comparison.csv
"""
import pandas as pd
import numpy as np
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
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


def run_kfold_cv(X, y, n_repeats=10, n_splits=5, seed=42):
    """
    Run repeated stratified k-fold CV with the same preprocessing
    as the main pipeline (SMOTE + RF).
    """
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=seed
    )

    fold_results = []
    for fold_i, (train_idx, test_idx) in enumerate(rskf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Impute + scale
        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # SMOTE
        minority_count = int(y_train.sum())
        if minority_count < 2:
            continue
        k = min(5, minority_count - 1)
        smote = SMOTE(k_neighbors=k, random_state=seed + fold_i)
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

        # RF with same default hyperparameters
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight='balanced', random_state=seed + fold_i, n_jobs=-1
        )
        rf.fit(X_train_sm, y_train_sm)

        y_prob = rf.predict_proba(X_test)[:, 1]
        y_pred = rf.predict(X_test)

        fold_results.append({
            'fold': fold_i,
            'ROC-AUC': roc_auc_score(y_test, y_prob),
            'PR-AUC': average_precision_score(y_test, y_prob),
            'F1': f1_score(y_test, y_pred),
        })

    return pd.DataFrame(fold_results)


def main():
    df, gm_cols, accident_cols = load_data()
    feature_cols = DEMO_COLS + gm_cols

    print("=" * 60)
    print("Repeated Stratified K-Fold CV (10x5-fold = 50 evaluations)")
    print("=" * 60)

    kfold_rows = []

    for (lo, hi), label in zip(AGE_BINS, AGE_LABELS):
        sub = df[(df['Age'] >= lo) & (df['Age'] < hi)].copy()
        y = sub['AccidentAll'].values
        X = sub[feature_cols].values
        n_pos = int(y.sum())
        print(f"\n--- Age {label} (n={len(sub)}, crash+={n_pos}) ---")

        fold_df = run_kfold_cv(X, y, n_repeats=10, n_splits=5, seed=42)

        kfold_rows.append({
            'Age Group': label,
            'Method': 'K-Fold CV (10x5)',
            'ROC-AUC Mean': f"{fold_df['ROC-AUC'].mean():.3f}",
            'ROC-AUC SD': f"{fold_df['ROC-AUC'].std():.3f}",
            'PR-AUC Mean': f"{fold_df['PR-AUC'].mean():.3f}",
            'PR-AUC SD': f"{fold_df['PR-AUC'].std():.3f}",
            'F1 Mean': f"{fold_df['F1'].mean():.3f}",
            'F1 SD': f"{fold_df['F1'].std():.3f}",
            'N_evaluations': len(fold_df),
        })
        print(f"  ROC-AUC: {fold_df['ROC-AUC'].mean():.3f} +/- {fold_df['ROC-AUC'].std():.3f}")
        print(f"  PR-AUC:  {fold_df['PR-AUC'].mean():.3f} +/- {fold_df['PR-AUC'].std():.3f}")

    # Save k-fold results
    kfold_df = pd.DataFrame(kfold_rows)
    outpath = os.path.join(OUT_DIR, 'kfold_cv_results.csv')
    kfold_df.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {outpath}")

    # Compare with bootstrap results
    if os.path.exists(RF_CSV):
        rf_df = pd.read_csv(RF_CSV, encoding='utf-8-sig')
        comparison_rows = []

        for _, krow in kfold_df.iterrows():
            age = krow['Age Group']
            rf_row = rf_df[rf_df['Age Group'] == age]
            if rf_row.empty:
                continue
            rf_row = rf_row.iloc[0]

            kf_roc = float(krow['ROC-AUC Mean'])
            kf_pr = float(krow['PR-AUC Mean'])
            # Parse combined format '0.872 ± 0.035'
            bs_roc_str = str(rf_row['ROC-AUC']).replace('±', '+/-')
            bs_roc = float(bs_roc_str.split('+/-')[0].strip())
            bs_pr_str = str(rf_row['PR-AUC']).replace('±', '+/-')
            bs_pr = float(bs_pr_str.split('+/-')[0].strip())

            comparison_rows.append({
                'Age Group': age,
                'Bootstrap ROC-AUC': bs_roc_str.strip(),
                'K-Fold ROC-AUC': f"{kf_roc:.3f} +/- {float(krow['ROC-AUC SD']):.3f}",
                'Delta ROC-AUC': f"{kf_roc - bs_roc:+.3f}",
                'Bootstrap PR-AUC': bs_pr_str.strip(),
                'K-Fold PR-AUC': f"{kf_pr:.3f} +/- {float(krow['PR-AUC SD']):.3f}",
                'Delta PR-AUC': f"{kf_pr - bs_pr:+.3f}",
            })

        comp_df = pd.DataFrame(comparison_rows)
        comppath = os.path.join(OUT_DIR, 'kfold_vs_bootstrap_comparison.csv')
        comp_df.to_csv(comppath, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {comppath}")
        print("\n=== Bootstrap vs K-Fold Comparison ===")
        print(comp_df.to_string(index=False))
    else:
        print(f"\nBootstrap results not found at {RF_CSV}")
        print("Run the main pipeline first to generate comparison data.")

    print(kfold_df.to_string(index=False))


if __name__ == '__main__':
    main()
