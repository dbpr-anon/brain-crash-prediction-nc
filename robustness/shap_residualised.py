"""
06_shap_totalgm_residualised.py
Re-run SHAP analysis on TotalGM-residualised regional volumes to isolate
region-specific contributions after removing the global brain-size effect.

For each region, regress volume on TotalGM (sum of all 100 regions) and use
the residual as the feature. Then re-run RF + TreeSHAP with the same pipeline.

Input:  neuro_crash_features.xlsx
Output: scripts/output/shap_residualised_results.csv
        scripts/output/shap_residualised_vs_original.csv
        scripts/output/shap_residualised_top15.csv
"""
import pandas as pd
import numpy as np
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root
DATA_FILE = os.path.join(BASE_DIR, 'data', 'neuro_crash_features.xlsx')
SHAP_ORIGINAL = os.path.join(
    BASE_DIR, 'output', 'summary_tables', 'Combined_SHAP_Overall.csv'
)
OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

AGE_BINS = [(30, 40), (40, 50), (50, 60), (60, 70)]
AGE_LABELS = ['30-39', '40-49', '50-59', '60-69']
EXCLUDE_COLS = ['ID', 'Accident16', 'Accident17']
DEMO_COLS = ['Age', 'Sex', 'AvgDriveKM']


def load_data():
    """Load dataset and identify columns."""
    df = pd.read_excel(DATA_FILE)
    accident_cols = [c for c in df.columns if c.startswith('Accident')
                     and c not in EXCLUDE_COLS]
    gm_cols = [c for c in df.columns
               if c not in DEMO_COLS + accident_cols + EXCLUDE_COLS + ['ID']]
    return df, gm_cols, accident_cols


def residualise_on_totalgm(df, gm_cols):
    """
    For each GM region, regress on TotalGM and replace with residual.
    TotalGM = sum of all 100 regional volumes (ICV-normalised).
    Returns a copy of df with residualised GM columns.
    """
    from sklearn.linear_model import LinearRegression

    df_res = df.copy()

    # Compute TotalGM
    totalgm = df[gm_cols].sum(axis=1).values.reshape(-1, 1)

    for col in gm_cols:
        y = df[col].values
        # Handle NaN: skip NaN rows for fitting
        valid = ~(np.isnan(y) | np.isnan(totalgm.ravel()))
        if valid.sum() < 10:
            continue

        lr = LinearRegression()
        lr.fit(totalgm[valid], y[valid])
        predicted = lr.predict(totalgm)
        residual = y - predicted
        df_res[col] = residual

    return df_res


def run_shap_pipeline(X, y, feature_names, n_bootstraps=20, seed_base=42):
    """Run RF pipeline with TreeSHAP and return SHAP values."""
    try:
        import shap
    except ImportError:
        print("ERROR: shap package not installed. Run: pip install shap")
        return None

    all_shap = []
    metrics = []

    for boot_i in range(n_bootstraps):
        seed = seed_base + boot_i
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )

        imputer = SimpleImputer(strategy='median')
        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        # Keep unscaled test set for SHAP (as in main pipeline)
        X_test_for_shap = X_test_imp.copy()

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train_imp)
        X_test_sc = scaler.transform(X_test_imp)

        minority_count = int(y_train.sum())
        if minority_count < 2:
            continue
        k = min(5, minority_count - 1)
        smote = SMOTE(k_neighbors=k, random_state=seed)
        X_train_sm, y_train_sm = smote.fit_resample(X_train_sc, y_train)

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight='balanced', random_state=seed, n_jobs=-1
        )
        rf.fit(X_train_sm, y_train_sm)

        y_prob = rf.predict_proba(X_test_sc)[:, 1]
        metrics.append({
            'ROC-AUC': roc_auc_score(y_test, y_prob),
            'PR-AUC': average_precision_score(y_test, y_prob),
        })

        # TreeSHAP on imputed (unscaled) test set
        # Note: SHAP is computed on the scaled test set since RF was trained
        # on scaled data
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_test_sc)

        # shap_values[1] = class 1 (crash positive)
        if isinstance(shap_values, list):
            sv = np.array(shap_values[1])
        else:
            sv = np.array(shap_values)

        # Ensure 2D (n_samples x n_features)
        if sv.ndim == 3:
            sv = sv[:, :, 1]  # take class 1 slice

        # Mean absolute SHAP per feature
        mean_abs = np.abs(sv).mean(axis=0).ravel()
        mean_dir = sv.mean(axis=0).ravel()
        all_shap.append({'mean_abs': mean_abs, 'mean_dir': mean_dir})

    if not all_shap:
        return None

    # Average across bootstraps
    avg_abs = np.mean([s['mean_abs'] for s in all_shap], axis=0).ravel()
    avg_dir = np.mean([s['mean_dir'] for s in all_shap], axis=0).ravel()
    met_df = pd.DataFrame(metrics)

    result_rows = []
    for i, feat in enumerate(feature_names):
        result_rows.append({
            'Feature': feat,
            'SHAP_MeanAbs': float(avg_abs[i]),
            'SHAP_MeanDir': float(avg_dir[i]),
        })

    result_df = pd.DataFrame(result_rows).sort_values(
        'SHAP_MeanAbs', ascending=False
    ).reset_index(drop=True)

    return result_df, met_df


def main():
    df, gm_cols, accident_cols = load_data()
    print(f"Dataset: {len(df)} rows, {len(gm_cols)} GM regions")

    # Residualise GM volumes on TotalGM
    print("Residualising regional volumes on TotalGM...")
    df_res = residualise_on_totalgm(df, gm_cols)

    feature_cols = DEMO_COLS + gm_cols
    all_results = []

    for (lo, hi), label in zip(AGE_BINS, AGE_LABELS):
        print(f"\n{'='*50}")
        print(f"Age group: {label}")
        print(f"{'='*50}")

        sub = df_res[(df_res['Age'] >= lo) & (df_res['Age'] < hi)].copy()
        y = sub['AccidentAll'].values
        X = sub[feature_cols].values
        n_pos = int(y.sum())
        print(f"  n={len(sub)}, crash+={n_pos}")

        result = run_shap_pipeline(X, y, feature_cols, n_bootstraps=20)
        if result is None:
            print(f"  Skipped (insufficient data)")
            continue

        shap_df, met_df = result
        shap_df['Age Group'] = label

        print(f"  ROC-AUC: {met_df['ROC-AUC'].mean():.3f} +/- {met_df['ROC-AUC'].std():.3f}")
        print(f"  PR-AUC:  {met_df['PR-AUC'].mean():.3f} +/- {met_df['PR-AUC'].std():.3f}")
        print(f"  Top 5 SHAP (residualised):")
        top5 = shap_df[~shap_df['Feature'].isin(DEMO_COLS)].head(5)
        for _, row in top5.iterrows():
            direction = "protective" if row['SHAP_MeanDir'] < 0 else "risk"
            print(f"    {row['Feature']}: |SHAP|={row['SHAP_MeanAbs']:.4f} ({direction})")

        all_results.append(shap_df)

    if not all_results:
        print("No results produced.")
        return

    # Combine all age groups
    combined = pd.concat(all_results, ignore_index=True)
    outpath = os.path.join(OUT_DIR, 'shap_residualised_results.csv')
    combined.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {outpath}")

    # Top 15 brain regions (excluding demographics), averaged across ages
    brain_only = combined[~combined['Feature'].isin(DEMO_COLS)]
    avg_shap = brain_only.groupby('Feature')['SHAP_MeanAbs'].mean().reset_index()
    avg_shap = avg_shap.sort_values('SHAP_MeanAbs', ascending=False)
    top15 = avg_shap.head(15)
    top15_path = os.path.join(OUT_DIR, 'shap_residualised_top15.csv')
    top15.to_csv(top15_path, index=False, encoding='utf-8-sig')
    print(f"Saved: {top15_path}")
    print("\nTop 15 brain regions (TotalGM-residualised, averaged across age groups):")
    for i, (_, row) in enumerate(top15.iterrows(), 1):
        print(f"  {i:2d}. {row['Feature']}: |SHAP|={row['SHAP_MeanAbs']:.4f}")

    # Compare with original SHAP if available
    if os.path.exists(SHAP_ORIGINAL):
        orig = pd.read_csv(SHAP_ORIGINAL, encoding='utf-8-sig')
        orig_brain = orig[~orig['Feature'].isin(DEMO_COLS)].copy()
        orig_top15 = set(orig_brain.nlargest(15, orig_brain.columns[orig_brain.columns.str.contains('SHAP_MeanAbs')][0])['Feature'])
        res_top15 = set(top15['Feature'])

        overlap = orig_top15 & res_top15
        jaccard = len(overlap) / len(orig_top15 | res_top15)

        comp_path = os.path.join(OUT_DIR, 'shap_residualised_vs_original.csv')
        comp_rows = []
        for feat in sorted(orig_top15 | res_top15):
            in_orig = feat in orig_top15
            in_res = feat in res_top15
            orig_val = orig_brain.loc[orig_brain['Feature'] == feat, orig_brain.columns[orig_brain.columns.str.contains('SHAP_MeanAbs')][0]]
            orig_val = orig_val.values[0] if len(orig_val) > 0 else np.nan
            res_val = avg_shap.loc[avg_shap['Feature'] == feat, 'SHAP_MeanAbs']
            res_val = res_val.values[0] if len(res_val) > 0 else np.nan
            comp_rows.append({
                'Feature': feat,
                'Original |SHAP|': f"{orig_val:.4f}" if not np.isnan(orig_val) else '',
                'Residualised |SHAP|': f"{res_val:.4f}" if not np.isnan(res_val) else '',
                'In Original Top 15': 'Yes' if in_orig else 'No',
                'In Residualised Top 15': 'Yes' if in_res else 'No',
            })
        pd.DataFrame(comp_rows).to_csv(comp_path, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {comp_path}")
        print(f"\nOriginal vs Residualised top-15 comparison:")
        print(f"  Overlap: {len(overlap)} features")
        print(f"  Jaccard: {jaccard:.3f}")
        print(f"  Shared: {', '.join(sorted(overlap)) if overlap else 'None'}")


if __name__ == '__main__':
    main()
