"""
01_temporal_subgroup_analysis.py
Split crash history into recent (0-3 years) vs distant (4-10 years) subgroups
and re-run the RF pipeline on each to assess temporal stability.

NOTE: This script requires a 'CrashYears' or similar temporal column in the
data. If the current dataset only has binary crash indicators (AccidentAll),
then this analysis cannot be performed without additional data.
The script will check for temporal columns and report accordingly.

Input:  neuro_crash_features.xlsx
Output: scripts/output/temporal_subgroup_results.csv
        scripts/output/temporal_subgroup_comparison.csv
"""
import pandas as pd
import numpy as np
import os
import sys
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root
DATA_FILE = os.path.join(BASE_DIR, 'data', 'neuro_crash_features.xlsx')
OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

AGE_BINS = [(30, 40), (40, 50), (50, 60), (60, 70)]
AGE_LABELS = ['30-39', '40-49', '50-59', '60-69']
EXCLUDE_COLS = ['ID', 'Accident16', 'Accident17']
DEMO_COLS = ['Age', 'Sex', 'AvgDriveKM']

# Potential temporal columns (check data)
TEMPORAL_CANDIDATES = [
    'CrashYear', 'CrashYears', 'AccidentYear', 'YearsSinceAccident',
    'Accident_Year', 'crash_year', 'Years_Since_Crash'
]


def load_data():
    """Load dataset and identify columns."""
    df = pd.read_excel(DATA_FILE)
    accident_cols = [c for c in df.columns if c.startswith('Accident')
                     and c not in EXCLUDE_COLS]
    gm_cols = [c for c in df.columns
               if c not in DEMO_COLS + accident_cols + EXCLUDE_COLS + ['ID']]
    return df, gm_cols, accident_cols


def check_temporal_columns(df):
    """Check if temporal data is available."""
    print("=== Checking for temporal columns ===")
    print(f"All columns ({len(df.columns)}):")
    for col in sorted(df.columns):
        print(f"  {col}")

    found = [c for c in TEMPORAL_CANDIDATES if c in df.columns]
    if found:
        print(f"\nTemporal columns found: {found}")
        return found
    else:
        print("\nNo temporal columns found in the dataset.")
        print("The dataset contains only binary crash indicators (0/1).")
        print("Temporal subgroup analysis requires crash timing information.")
        return []


def run_rf_pipeline(X, y, feature_cols, n_bootstraps=20, label=''):
    """Run simplified RF pipeline and return metrics."""
    results = []
    for boot_i in range(n_bootstraps):
        seed = 42 + boot_i
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )

        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        minority_count = int(y_train.sum())
        if minority_count < 2:
            continue
        k = min(5, minority_count - 1)
        smote = SMOTE(k_neighbors=k, random_state=seed)
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight='balanced', random_state=seed, n_jobs=-1
        )
        rf.fit(X_train_sm, y_train_sm)

        y_prob = rf.predict_proba(X_test)[:, 1]
        y_pred = rf.predict(X_test)

        results.append({
            'ROC-AUC': roc_auc_score(y_test, y_prob),
            'PR-AUC': average_precision_score(y_test, y_prob),
            'F1': f1_score(y_test, y_pred),
        })

    if not results:
        return None
    res_df = pd.DataFrame(results)
    return {
        'Label': label,
        'ROC-AUC': f"{res_df['ROC-AUC'].mean():.3f} +/- {res_df['ROC-AUC'].std():.3f}",
        'PR-AUC': f"{res_df['PR-AUC'].mean():.3f} +/- {res_df['PR-AUC'].std():.3f}",
        'F1': f"{res_df['F1'].mean():.3f} +/- {res_df['F1'].std():.3f}",
        'N_boots': len(results),
    }


def run_analysis_if_temporal(df, gm_cols, temporal_col, n_bootstraps=20):
    """Run temporal subgroup analysis if temporal data exists."""
    feature_cols = DEMO_COLS + gm_cols
    rows = []

    for (lo, hi), label in zip(AGE_BINS, AGE_LABELS):
        sub = df[(df['Age'] >= lo) & (df['Age'] < hi)].copy()
        print(f"\n--- Age {label} (n={len(sub)}) ---")

        # Split by temporal column
        # Assume: recent = 0-3 years, distant = 4-10 years
        crash_pos = sub[sub['AccidentAll'] == 1]
        crash_neg = sub[sub['AccidentAll'] == 0]

        recent = crash_pos[crash_pos[temporal_col] <= 3]
        distant = crash_pos[crash_pos[temporal_col] > 3]

        print(f"  Crash+: {len(crash_pos)}, Recent: {len(recent)}, Distant: {len(distant)}")

        # Recent crashes vs no crash
        for subgroup_name, subgroup_pos in [('Recent (0-3yr)', recent),
                                             ('Distant (4-10yr)', distant)]:
            combined = pd.concat([subgroup_pos, crash_neg])
            X = combined[feature_cols].values
            y = combined['AccidentAll'].values

            if y.sum() < 5:
                print(f"  Skipping {subgroup_name}: too few positives ({y.sum()})")
                continue

            result = run_rf_pipeline(X, y, feature_cols, n_bootstraps,
                                     label=f"{label} - {subgroup_name}")
            if result:
                result['Age Group'] = label
                result['Subgroup'] = subgroup_name
                result['N_positive'] = int(y.sum())
                result['N_total'] = len(y)
                rows.append(result)

    return pd.DataFrame(rows)


def run_proxy_analysis(df, gm_cols, n_bootstraps=20):
    """
    If no temporal column exists, run proxy analyses:
    1. Compare crash-type-specific models as proxies for severity/recency
    2. Report data limitations
    """
    feature_cols = DEMO_COLS + gm_cols
    rows = []

    crash_types = {
        'All.Tct': 'AccidentAll',
        'Tct.1 (Parking)': 'Accident01',
        'Tct.2 (Intersection)': 'Accident02',
        'Tct.3 (Rear-end)': 'Accident03',
        'Tct.4 (Post-parking)': 'Accident04',
        'Tct.5 (Wall/rail)': 'Accident05',
        'Tct.6 (Lane-change)': 'Accident06',
    }

    for (lo, hi), age_label in zip(AGE_BINS, AGE_LABELS):
        sub = df[(df['Age'] >= lo) & (df['Age'] < hi)].copy()
        print(f"\n--- Age {age_label} (n={len(sub)}) ---")

        for crash_name, crash_col in crash_types.items():
            if crash_col not in sub.columns:
                continue
            y = sub[crash_col].values
            X = sub[feature_cols].values

            n_pos = int(y.sum())
            if n_pos < 5:
                print(f"  Skipping {crash_name}: too few positives ({n_pos})")
                continue

            result = run_rf_pipeline(X, y, feature_cols, n_bootstraps,
                                     label=f"{age_label} - {crash_name}")
            if result:
                result['Age Group'] = age_label
                result['Crash Type'] = crash_name
                result['N_positive'] = n_pos
                result['N_total'] = len(y)
                rows.append(result)

    return pd.DataFrame(rows)


def main():
    df, gm_cols, accident_cols = load_data()
    print(f"Dataset: {len(df)} rows, {len(df.columns)} columns")
    print(f"GM regions: {len(gm_cols)}")

    temporal_cols = check_temporal_columns(df)

    if temporal_cols:
        print(f"\n=== Running temporal subgroup analysis using '{temporal_cols[0]}' ===")
        results = run_analysis_if_temporal(df, gm_cols, temporal_cols[0])
        outpath = os.path.join(OUT_DIR, 'temporal_subgroup_results.csv')
        results.to_csv(outpath, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {outpath}")
        print(results.to_string(index=False))
    else:
        print("\n" + "=" * 60)
        print("TEMPORAL SUBGROUP ANALYSIS NOT POSSIBLE")
        print("=" * 60)
        print("""
The dataset contains only binary crash indicators (Accident01-06, AccidentAll).
No temporal information (crash year or years since crash) is available.

To perform this analysis, the dataset would need a column indicating
when crashes occurred (e.g., 'YearsSinceCrash' or 'CrashYear').

Running crash-type-specific analysis as a proxy instead...
""")
        results = run_proxy_analysis(df, gm_cols, n_bootstraps=20)
        outpath = os.path.join(OUT_DIR, 'crash_type_specific_results.csv')
        results.to_csv(outpath, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {outpath}")
        print(results.to_string(index=False))

        # Save a report about temporal limitations
        report = os.path.join(OUT_DIR, 'temporal_analysis_report.txt')
        with open(report, 'w') as f:
            f.write("Temporal Subgroup Analysis Report\n")
            f.write("=" * 40 + "\n\n")
            f.write("Status: NOT FEASIBLE with current data\n\n")
            f.write("Reason: The dataset (neuro_crash_features.xlsx) contains only\n")
            f.write("binary crash indicators (0/1) for each crash type.\n")
            f.write("No temporal information about when crashes occurred is available.\n\n")
            f.write("Recommendation: This should be noted as a limitation.\n")
            f.write("The 10-year recall window is already discussed in the manuscript.\n")
            f.write("If crash timing data becomes available, this script can be\n")
            f.write("re-run to compare recent vs. distant crashes.\n\n")
            f.write("Proxy analysis: Crash-type-specific results saved to\n")
            f.write("crash_type_specific_results.csv\n")
        print(f"Saved: {report}")


if __name__ == '__main__':
    main()
