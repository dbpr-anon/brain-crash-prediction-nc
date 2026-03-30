# -*- coding: utf-8 -*-
"""
RandomForest + RFECV + SHAP pipeline  — Sex-Stratified Version
=======================================================
Based on: RandomForest-Lasso-pipeline-v01-RFECV-SHAP.py (v02)

Added for sex-stratified analyses:
  --sex       Filter participants to a specific sex group before running the pipeline.
              Values: 'male', 'female', or omit for all participants combined.
              Auto-detects the numeric/string encoding of Sex from the data.
  --sex-col   Column name for sex in the data (default: 'Sex')

All features (Age, Sex, AvgDriveKM, 100 GM regions) are retained in the
feature set regardless of sex group. RFECV decides whether Sex is informative
within a sex-homogeneous subsample.

Output directory structure:
  output/{timestamp}/sex_male/rfecv-shap/     — male-only run
  output/{timestamp}/sex_female/rfecv-shap/   — female-only run
  output/{timestamp}/sex_all/rfecv-shap/      — pooled (no --sex flag)
"""

import os
import sys
import json
import time
import shutil
import argparse
import warnings
import joblib
import traceback
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, safe on headless workstations
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve, auc
)
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
from scipy import stats

from imblearn.over_sampling import SMOTE
from openpyxl import Workbook

try:
    import shap as shap_lib
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] shap not installed. Install with: pip install shap")
    print("       SHAP outputs will be skipped for this run.")

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ============================================================
# 1. ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="RandomForest + RFECV + SHAP pipeline for crash-risk prediction"
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to input Excel file (default: neuro_crash_features.xlsx in script dir)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Base output directory (default: output/<timestamp>/ in script dir)'
    )
    parser.add_argument(
        '--bootstraps', type=int, default=20,
        help='Number of bootstrap iterations (default: 20)'
    )
    parser.add_argument(
        '--skip-shap', action='store_true',
        help='Skip SHAP computation (faster, useful for testing pipeline changes)'
    )
    parser.add_argument(
        '--sex', type=str, default=None,
        choices=['male', 'female'],
        help='Filter participants by sex: "male" or "female". Omit to use all participants.'
    )
    parser.add_argument(
        '--sex-col', type=str, default='Sex',
        help='Column name for sex in the input data (default: Sex)'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume incomplete run: skip runs where model files already exist'
    )
    return parser.parse_args()


# ============================================================
# 2. CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
args       = parse_args()

# --- Sex group (must be resolved before base_output_dir is set) ---
SEX_FILTER  = args.sex        # 'male', 'female', or None
SEX_COL     = args.sex_col    # column name, default 'Sex'
sex_label   = SEX_FILTER if SEX_FILTER is not None else 'all'

# --- Paths ---
# Default data: neuro_crash_features.xlsx in the same directory as this script.
# Copy the file here so no --data argument is needed.
DATA_FILE = args.data or os.path.join(SCRIPT_DIR, "..", "data", "neuro_crash_features.xlsx")

_now       = datetime.now()
_stamp     = _now.strftime("%Y%m%d_%H%M")
current_dt = _stamp  # used in all output filenames

# --- Resume mode: auto-detect and reuse existing output folder ---
if args.resume:
    # If --output is explicitly given, use it directly (skip auto-detect)
    if args.output:
        base_output_dir = args.output
        # Extract timestamp from the output path (e.g., .../20260301_1942/sex_all/...)
        import re as _re
        _ts_match = _re.search(r'(\d{8}_\d{4})', args.output)
        if _ts_match:
            current_dt = _ts_match.group(1)
        print(f"[RESUME] Using explicitly specified output folder: {base_output_dir}")
        print(f"[RESUME] Timestamp: {current_dt}")
    # Look for existing output folder matching current sex_label
    parent_dir = os.path.join(SCRIPT_DIR, "output")
    if not args.output and os.path.isdir(parent_dir):
        for folder in sorted(os.listdir(parent_dir), reverse=True):
            # Find the most recent sex_{sex_label}/rfecv-shap folder
            candidate_path = os.path.join(parent_dir, folder, f"sex_{sex_label}", "rfecv-shap")
            if os.path.isdir(candidate_path):
                base_output_dir = candidate_path
                # Extract timestamp from folder name (YYYYMMDD_HHMM format: 13 chars with _ at position 8)
                current_dt = folder if len(folder) == 13 and folder[8] == '_' else _stamp
                print(f"[RESUME] Using existing output folder: {base_output_dir}")
                print(f"[RESUME] Timestamp: {current_dt}")
                break
        else:
            # No existing folder found, use fresh output
            base_output_dir = args.output or os.path.join(
                SCRIPT_DIR, "output", _stamp, f"sex_{sex_label}", "rfecv-shap"
            )
            print(f"[RESUME] No existing output folder found; using fresh output: {base_output_dir}")
    else:
        # Parent director doesn't exist, use fresh output
        base_output_dir = args.output or os.path.join(
            SCRIPT_DIR, "output", _stamp, f"sex_{sex_label}", "rfecv-shap"
        )
else:
    base_output_dir = args.output or os.path.join(
        SCRIPT_DIR, "output", _stamp, f"sex_{sex_label}", "rfecv-shap"
    )

os.makedirs(base_output_dir, exist_ok=True)

# Sub-directories
calib_dir  = os.path.join(base_output_dir, "calibration")
pr_dir     = os.path.join(base_output_dir, "pr")
dca_dir    = os.path.join(base_output_dir, "dca")
roc_dir    = os.path.join(base_output_dir, "roc")
sel_dir    = os.path.join(base_output_dir, "selection")
shap_dir   = os.path.join(base_output_dir, "shap")
met_dir    = os.path.join(base_output_dir, "metrics")
tab_dir    = os.path.join(base_output_dir, "tables")
fig_dir    = os.path.join(base_output_dir, "figures")
models_dir = os.path.join(base_output_dir, "models")
for d in (calib_dir, pr_dir, dca_dir, roc_dir, sel_dir, shap_dir, met_dir, tab_dir, fig_dir, models_dir):
    os.makedirs(d, exist_ok=True)

# --- User switches (same defaults as v01) ---
RUN_END_ANALYSES  = True   # calibration / PR / DCA post-loop
SAVE_FIGURES      = True
DEFAULT_THRESHOLD = 0.5
BELT_BOOTSTRAPS   = 200    # bootstrap reps for calibration CI bands
DCA_THRESHOLDS    = np.arange(0.01, 0.51, 0.01)
n_bootstraps      = args.bootstraps

RUN_SHAP = SHAP_AVAILABLE and not args.skip_shap

# --- RF hyperparameter grid (identical to v01) ---
RF_PARAM_GRID = {
    'n_estimators':    [200, 400],
    'max_depth':       [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf':  [1, 2],
    'class_weight':    ['balanced', 'balanced_subsample'],
}

# --- RFECV settings (identical to v01) ---
RFECV_CV_SPLITS = 5
RFECV_SCORING   = 'f1'

# --- Nature Communications figure style ---
plt.rcParams.update({
    'font.family':      'Arial',
    'font.size':         8,
    'axes.titlesize':    9,
    'axes.labelsize':    8,
    'xtick.labelsize':   7,
    'ytick.labelsize':   7,
    'legend.fontsize':   7,
    'figure.dpi':       300,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
    'savefig.pad_inches': 0.1,
    'axes.linewidth':    0.5,
    'lines.linewidth':   1.0,
})

AGE_COLORS = {
    '30-40': '#2E86AB', '40-50': '#A23B72',
    '50-60': '#F18F01', '60-70': '#C73E1D', '30-70': '#3B1F2B',
}
AGE_LABELS = {
    '30-40': '30-39', '40-50': '40-49',
    '50-60': '50-59', '60-70': '60-69', '30-70': '30-69',
}
CRASH_LABELS_SHORT = {
    'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
    'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
    'AccidentAll': 'All.Tct',
}


# ============================================================
# 3. LOAD DATA
# ============================================================

print(f"Loading data: {DATA_FILE}")
if not os.path.isfile(DATA_FILE):
    print(f"[ERROR] Data file not found: {DATA_FILE}")
    print("  Use --data PATH to specify the correct location.")
    sys.exit(1)

datas = pd.read_excel(DATA_FILE)

if 'ID' in datas.columns:
    datas['SubjectID'] = datas['ID'].astype(str)
else:
    datas['SubjectID'] = datas.index.astype(str)

age_combinations   = [(30, 40), (40, 50), (50, 60), (60, 70), (30, 70)]
accident_columns   = [c for c in datas.columns if c.startswith('Accident')]
exclude_columns    = {'Accident16', 'Accident17'}
selected_accidents = [c for c in accident_columns if c not in exclude_columns]

# --- Sex-group filtering ---
if SEX_FILTER is not None:
    if SEX_COL not in datas.columns:
        print(f"[ERROR] Sex column '{SEX_COL}' not found in data.")
        print(f"  Available columns: {list(datas.columns)}")
        sys.exit(1)
    sex_vals_unique = sorted(datas[SEX_COL].dropna().unique())
    print(f"  Detected {SEX_COL} values: {sex_vals_unique}")
    if len(sex_vals_unique) < 2:
        print(f"[ERROR] Only one sex value found: {sex_vals_unique}. Cannot stratify.")
        sys.exit(1)
    # Map 'male'/'female' to actual data values
    # Convention: larger value = male (1 or 2 in binary-coded Japanese datasets)
    # or as specified by the user. Here we auto-detect: max value = male.
    _male_val   = max(sex_vals_unique)
    _female_val = min(sex_vals_unique)
    if SEX_FILTER == 'male':
        datas = datas[datas[SEX_COL] == _male_val].copy()
        print(f"  Sex filter: MALE ({SEX_COL} == {_male_val})")
    else:  # 'female'
        datas = datas[datas[SEX_COL] == _female_val].copy()
        print(f"  Sex filter: FEMALE ({SEX_COL} == {_female_val})")
    print(f"  Participants after filtering: {len(datas):,}")
    if len(datas) < 50:
        print(f"[WARN] Very few participants ({len(datas)}) after sex filtering.")

print(f"  Participants:   {len(datas):,}")
print(f"  Crash columns:  {len(selected_accidents)}")
print(f"  Age groups:     {len(age_combinations)}")
print(f"  Bootstraps:     {n_bootstraps}")
print(f"  Total runs:     {len(age_combinations) * len(selected_accidents) * n_bootstraps:,}")
print(f"  SHAP:           {'enabled' if RUN_SHAP else 'disabled'}")
print(f"  Sex group:      {sex_label.upper()} ({'all participants' if sex_label == 'all' else f'{SEX_COL} filter applied'})")
print(f"  Output dir:     {base_output_dir}")
print("=" * 70)


# ============================================================
# 4. UTILITY FUNCTIONS
# ============================================================

def calculate_confusion_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tp, fp, tn, fn


def _safe_logit(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def cohen_d(a, b):
    """Cohen's d effect size between two 1-D arrays."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled = np.sqrt(
        ((na - 1) * np.std(a, ddof=1) ** 2 + (nb - 1) * np.std(b, ddof=1) ** 2)
        / (na + nb - 2)
    )
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else np.nan


def mean_abs_cal_error(y, p, n_bins=10):
    """Mean Absolute Calibration Error (MACE)."""
    df = pd.DataFrame({'y': y, 'p': p})
    df['bin'] = pd.cut(df['p'], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    grp = df.groupby('bin', observed=False).agg(pred=('p', 'mean'), obs=('y', 'mean'), n=('y', 'size'))
    grp = grp.dropna()
    if len(grp) == 0:
        return np.nan
    return float(np.average(np.abs(grp['pred'] - grp['obs']), weights=grp['n']))


def compute_ici_e50_e90(y, p):
    """
    ICI (Integrated Calibration Index), E50, and E90 via LOWESS smoothing.
    Requires statsmodels; returns (nan, nan, nan) if unavailable or computation fails.

    - ICI  = mean  |predicted_prob − loess_calibrated(predicted_prob)|
    - E50  = median absolute calibration error (individual-level)
    - E90  = 90th percentile absolute calibration error
    """
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        from scipy.interpolate import interp1d
        y_arr = np.asarray(y, dtype=float)
        p_arr = np.asarray(p, dtype=float)
        
        # Skip if data is problematic (all same predictions, etc.)
        if len(np.unique(p_arr)) < 3 or len(p_arr) < 10:
            return np.nan, np.nan, np.nan
            
        # frac: at least 50 observations smoothed, capped 0.10–0.75
        frac  = min(0.75, max(0.10, 50 / max(len(p_arr), 1)))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            # Use iter=3 (default is 3) and delta to speed up LOWESS
            sm    = lowess(y_arr, p_arr, frac=frac, it=3, delta=0.01*len(p_arr), return_sorted=True)
        
        # Check if LOWESS returned valid data
        if len(sm) < 2 or np.all(np.isnan(sm[:, 1])):
            return np.nan, np.nan, np.nan
            
        f     = interp1d(sm[:, 0], sm[:, 1], bounds_error=False,
                         fill_value=(float(sm[0, 1]), float(sm[-1, 1])))
        errors = np.abs(p_arr - f(p_arr))
        # Filter out NaN errors
        errors = errors[~np.isnan(errors)]
        if len(errors) == 0:
            return np.nan, np.nan, np.nan
        return float(np.mean(errors)), float(np.median(errors)), float(np.percentile(errors, 90))
    except Exception:
        return np.nan, np.nan, np.nan


# ============================================================
# 5. CALIBRATION / PR / DCA (preserved from v01, MACE added)
# ============================================================

def compute_calibration(y, p, n_bins=10, boot=BELT_BOOTSTRAPS):
    brier    = float(np.mean((p - y) ** 2))
    mace_val = mean_abs_cal_error(y, p, n_bins)

    lr    = LogisticRegression(fit_intercept=True, solver="lbfgs").fit(
        _safe_logit(p).reshape(-1, 1), y
    )
    alpha = float(lr.intercept_[0])
    beta  = float(lr.coef_[0, 0])

    rng = np.random.default_rng(42)
    A, B = [], []
    n = len(y)
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        try:
            lr_b = LogisticRegression(fit_intercept=True, solver="lbfgs").fit(
                _safe_logit(p[idx]).reshape(-1, 1), y[idx]
            )
            A.append(lr_b.intercept_[0])
            B.append(lr_b.coef_[0, 0])
        except Exception:
            continue

    a_lo, a_hi = (np.percentile(A, 2.5), np.percentile(A, 97.5)) if len(A) > 5 else (np.nan, np.nan)
    b_lo, b_hi = (np.percentile(B, 2.5), np.percentile(B, 97.5)) if len(B) > 5 else (np.nan, np.nan)

    df = pd.DataFrame({"y": y, "p": p}).sort_values("p")
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    rel = df.groupby("bin", observed=False).agg(
        pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")
    ).reset_index(drop=True)

    band = []
    for _ in range(boot):
        idx  = rng.integers(0, len(df), len(df))
        dfi  = df.iloc[idx]
        rel_i = dfi.groupby("bin", observed=False).agg(obs=("y", "mean")).reindex(rel.index)
        band.append(rel_i["obs"].values)
    if band:
        band        = np.vstack(band)
        rel["obs_lo"] = np.nanpercentile(band,  2.5, axis=0)
        rel["obs_hi"] = np.nanpercentile(band, 97.5, axis=0)
    else:
        rel["obs_lo"] = np.nan
        rel["obs_hi"] = np.nan

    ici_val, e50_val, e90_val = compute_ici_e50_e90(y, p)
    n_samp     = len(y)
    mean_pred  = float(np.mean(p))
    mean_obs   = float(np.mean(y))
    n_bins_act = int((rel["n"] > 0).sum())

    return {
        "brier": brier, "mace": mace_val,
        "ici": ici_val, "e50": e50_val, "e90": e90_val,
        "n": n_samp, "mean_pred": mean_pred, "mean_obs": mean_obs,
        "n_bins": n_bins_act,
        "alpha": alpha, "beta": beta,
        "alpha_ci": (a_lo, a_hi), "beta_ci": (b_lo, b_hi),
        "reliability": rel,
    }


def compute_pr(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return pd.DataFrame({"recall": rec, "precision": prec}), auc(rec, prec)


def compute_dca(y, p, thresholds=DCA_THRESHOLDS):
    y    = np.asarray(y).astype(int)
    p    = np.asarray(p)
    N    = len(y)
    prev = y.mean()
    rows = []
    for t in thresholds:
        preds_01 = (p >= t).astype(int)
        TP = int(np.sum((preds_01 == 1) & (y == 1)))
        FP = int(np.sum((preds_01 == 1) & (y == 0)))
        NB_model = (TP / N) - (FP / N) * (t / (1 - t))
        NB_all   =  prev   - (1 - prev) * (t / (1 - t))
        rows.append((t, NB_model, NB_all, 0.0))
    return pd.DataFrame(rows, columns=["threshold", "NB_model", "NB_all", "NB_none"])


# ============================================================
# 6. RFECV HELPER (preserved from v01)
# ============================================================

def append_rfecv_combined(min_age, max_age, accident, bootstrap, mask, selected_features, ranking):
    combined_path = os.path.join(sel_dir, "combined_rfecv_selection.csv")
    row = pd.DataFrame([{
        "MinAge":            min_age,
        "MaxAge":            max_age,
        "Accident":          accident,
        "Bootstrap":         bootstrap,
        "Mask":              json.dumps(mask.tolist()),
        "Selected_Features": json.dumps(selected_features),
        "Ranking":           json.dumps(ranking.tolist()),
    }])
    row.to_csv(
        combined_path, mode='a',
        header=not os.path.isfile(combined_path),
        index=False, encoding='utf-8-sig'
    )


def run_rfecv_selection(X_train_np, y_train_np, feature_names, agegrp, accident, bootstrap, seed=42):
    """
    Run RFECV with L1-penalised logistic regression as the selector.

    importance_getter uses np.abs(coef_).flatten() so that features with strong
    NEGATIVE coefficients (protective regions: larger volume → lower risk) are ranked
    by magnitude, not sign, and are not prematurely eliminated.

    seed is passed to the inner StratifiedKFold so that each bootstrap iteration
    uses a distinct (but deterministic) fold assignment.
    """
    selector_est = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
        ('clf',     LogisticRegression(penalty='l1', solver='liblinear', max_iter=2000, random_state=42)),
    ])
    rfecv = RFECV(
        estimator=selector_est,
        step=1,
        cv=StratifiedKFold(n_splits=RFECV_CV_SPLITS, shuffle=True, random_state=seed),
        scoring=RFECV_SCORING,
        n_jobs=-1,
        importance_getter=lambda est: np.abs(est.named_steps['clf'].coef_).flatten(),
    )

    class_counts = np.bincount(y_train_np.astype(int))
    if len(class_counts) < 2 or np.min(class_counts) < RFECV_CV_SPLITS:
        print(f"  [SKIP] RFECV: insufficient class samples")
        return np.array([False] * len(feature_names)), None, 0

    rfecv.fit(X_train_np, y_train_np)
    mask  = rfecv.support_
    k_opt = int(mask.sum())

    try:
        if hasattr(rfecv, "cv_results_"):
            curve = pd.DataFrame(rfecv.cv_results_)
        elif hasattr(rfecv, "grid_scores_"):
            curve = pd.DataFrame({"cv_score_mean": np.asarray(rfecv.grid_scores_)})
        else:
            curve = pd.DataFrame()
    except Exception:
        curve = pd.DataFrame()

    # Save mask
    pd.DataFrame({
        "Feature":  feature_names,
        "Selected": mask.astype(int),
        "Ranking":  rfecv.ranking_,
    }).to_csv(
        os.path.join(sel_dir, f"mask_{agegrp}_{accident}_boot{bootstrap}_{current_dt}.csv"),
        index=False, encoding='utf-8-sig'
    )

    # Append selection summary
    cv_best = (
        float(np.nanmax(curve["cv_score_mean"]))
        if "cv_score_mean" in curve.columns and len(curve) > 0
        else np.nan
    )
    pd.DataFrame([{
        "AgeGroup":           agegrp,
        "Accident":           accident,
        "Bootstrap":          bootstrap,
        "n_features_total":   len(feature_names),
        "n_features_selected": k_opt,
        "cv_best_score_mean": cv_best,
        "cv_best_score_std":  np.nan,
        "rfecv_step":         1,
        "rfecv_scoring":      RFECV_SCORING,
        "rfecv_cv_splits":    RFECV_CV_SPLITS,
    }]).to_csv(sel_summary_file, mode='a', header=False, index=False, encoding='utf-8-sig')

    min_age, max_age   = map(int, agegrp.split('-'))
    selected_feat_list = list(np.array(feature_names)[mask])
    append_rfecv_combined(min_age, max_age, accident, bootstrap, mask.astype(int), selected_feat_list, rfecv.ranking_)

    return mask, rfecv, k_opt


# ============================================================
# 7. CSV SINK INITIALISATION & LOGGING
# ============================================================

def init_csv(path, columns):
    # In resume mode, preserve existing CSV files that already have data rows.
    # Without this guard, init_csv overwrites accumulated metrics with headers only.
    if args.resume and os.path.isfile(path) and os.path.getsize(path) > 300:
        print(f"  [RESUME] Preserving existing file: {os.path.basename(path)}")
        return
    pd.DataFrame(columns=columns).to_csv(path, index=False, encoding='utf-8-sig')

# Pipeline logging function
def log_message(msg_type, message, agegrp="", accident="", bootstrap="", extra_data=""):
    """
    Log message to both console and CSV file.
    msg_type: INFO, WARN, ERROR, SUCCESS, SKIP
    bootstrap may be int or str; it is coerced to str for CSV storage.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    bootstrap  = str(bootstrap)   # accept int bootstrap_iteration without type errors
    print(f"  [{msg_type}] {message}")
    
    # Append to log CSV
    log_entry = pd.DataFrame([{
        "Timestamp": timestamp,
        "Type": msg_type,
        "AgeGroup": agegrp,
        "Accident": accident,
        "Bootstrap": bootstrap,
        "Message": message,
        "ExtraData": extra_data,
    }])
    log_entry.to_csv(log_file, mode='a', header=False, index=False, encoding='utf-8-sig')

preds_file = os.path.join(met_dir, f'predictions_test_{current_dt}.csv')
init_csv(preds_file, ["AgeGroup", "Accident", "Bootstrap", "SubjectID", "y_true", "p_hat", "threshold"])

sel_summary_file = os.path.join(sel_dir, f'selection_summary_{current_dt}.csv')
init_csv(sel_summary_file, [
    "AgeGroup", "Accident", "Bootstrap",
    "n_features_total", "n_features_selected",
    "cv_best_score_mean", "cv_best_score_std",
    "rfecv_step", "rfecv_scoring", "rfecv_cv_splits",
])

mdl_cv_file = os.path.join(met_dir, f'model_cv_results_{current_dt}.csv')
init_csv(mdl_cv_file, ["AgeGroup", "Accident", "Bootstrap", "best_params", "cv_best_score_mean", "cv_best_score_std"])

metrics_file = os.path.join(met_dir, f'run_metrics_{current_dt}.csv')
init_csv(metrics_file, [
    "AgeGroup", "Accident", "Bootstrap",
    "Train_Acc", "Train_Prec", "Train_Rec", "Train_F1", "Train_ROC_AUC",
    "Train_TP", "Train_FP", "Train_TN", "Train_FN",
    "Test_Acc", "Test_Prec", "Test_Rec", "Test_F1", "Test_ROC_AUC", "Test_PR_AUC",
    "Test_TP", "Test_FP", "Test_TN", "Test_FN",
    "Train_Count_0", "Train_Count_1", "Test_Count_0", "Test_Count_1",
])

# SHAP sink (NEW)
# SHAP_MeanAbs: mean |SHAP value| across test samples → importance magnitude
# SHAP_MeanDir: mean SHAP value across test samples  → direction
#               positive  = larger grey-matter volume → higher crash risk
#               negative  = larger grey-matter volume → lower crash risk
shap_file = os.path.join(shap_dir, f'shap_values_{current_dt}.csv')
init_csv(shap_file, [
    "AgeGroup", "Accident", "Bootstrap", "Feature",
    "SHAP_MeanAbs", "SHAP_MeanDir", "SHAP_StdAbs", "n_test_samples",
])

# Pipeline log file (NEW)
log_file = os.path.join(met_dir, f'pipeline_log_{current_dt}.csv')
init_csv(log_file, [
    "Timestamp", "Type", "AgeGroup", "Accident", "Bootstrap",
    "Message", "ExtraData",
])


# ============================================================
# 8. MAIN LOOP
# ============================================================

total_expected = len(age_combinations) * len(selected_accidents) * n_bootstraps
run_counter    = 0
n_completed    = 0
n_skipped      = 0

for (min_age, max_age) in age_combinations:
    # agegrp is an INTERNAL KEY of the form "30-40".  The filter is Age >= min_age and
    # Age < max_age, so "30-40" actually covers ages 30-39 (inclusive).  Display labels
    # are corrected via AGE_LABELS (e.g. "30-40" -> "30-39") in all output tables.
    agegrp            = f"{min_age}-{max_age}"
    age_filtered_data = datas[(datas['Age'] >= min_age) & (datas['Age'] < max_age)].copy()

    for accident_type in selected_accidents:
        data_X_df     = age_filtered_data.drop(columns=accident_columns)
        data_y_ser    = age_filtered_data[accident_type].astype(int)

        feature_names_full = [c for c in data_X_df.columns if c != "SubjectID"]
        X_full_np          = data_X_df[feature_names_full].to_numpy(dtype=float, copy=True)
        y_full_np          = data_y_ser.to_numpy(dtype=int, copy=True)
        subj_ids_full      = data_X_df["SubjectID"].astype(str).values

        for bootstrap_iteration in range(n_bootstraps):
            run_counter += 1
            print(f"\n[{run_counter}/{total_expected}] Age={agegrp} | {accident_type} | Boot={bootstrap_iteration}")

            # --- Resume check: skip if model already exists ---
            model_filename = f"model_{agegrp}_{accident_type}_boot{bootstrap_iteration:02d}.pkl"
            model_path = os.path.join(models_dir, model_filename)
            if args.resume and os.path.isfile(model_path):
                log_message("SKIP", f"Model already exists (resume mode)", agegrp, accident_type, bootstrap_iteration, f"path={model_path}")
                n_skipped += 1
                continue

            seed = 42 + bootstrap_iteration
            X_boot, y_boot, ids_boot = resample(
                X_full_np, y_full_np, subj_ids_full,
                n_samples=len(y_full_np), random_state=seed
            )
            boot_class_dist = np.bincount(y_boot.astype(int))
            log_message("INFO", f"Bootstrap sample created: n={len(y_boot)}, class_dist={boot_class_dist}",
                       agegrp, accident_type, bootstrap_iteration, f"seed={seed};dist={boot_class_dist.tolist()}")

            if len(y_full_np) < 5:
                log_message("SKIP", f"Too few samples: {len(y_full_np)}", agegrp, accident_type, bootstrap_iteration)
                n_skipped += 1
                continue

            # Check if any class has < 2 samples (required for stratified split)
            if len(boot_class_dist) < 2 or np.min(boot_class_dist) < 2:
                log_message("SKIP", f"Insufficient class balance for stratified split: {boot_class_dist} (min class={np.min(boot_class_dist)})",
                           agegrp, accident_type, bootstrap_iteration, f"class_dist={boot_class_dist.tolist()};min={int(np.min(boot_class_dist))}")
                n_skipped += 1
                continue

            X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
                X_boot, y_boot, ids_boot,
                test_size=0.30, stratify=y_boot, random_state=seed
            )
            train_class_dist = np.bincount(y_train.astype(int))
            test_class_dist = np.bincount(y_test.astype(int))
            log_message("INFO", f"Train/test split: Train n={len(y_train)} {train_class_dist}, Test n={len(y_test)} {test_class_dist}",
                       agegrp, accident_type, bootstrap_iteration, 
                       f"train_size={len(y_train)};test_size={len(y_test)};train_dist={train_class_dist.tolist()};test_dist={test_class_dist.tolist()}")

            if len(np.unique(y_test)) < 2:
                log_message("SKIP", f"Only one class in test set: {np.unique(y_test)}", 
                           agegrp, accident_type, bootstrap_iteration, f"unique_classes={np.unique(y_test).tolist()}")
                n_skipped += 1
                continue

            # --- RFECV ---
            log_message("INFO", f"Running RFECV on {len(feature_names_full)} features", agegrp, accident_type, bootstrap_iteration)
            mask, rfecv_obj, k_opt = run_rfecv_selection(
                X_train, y_train, feature_names_full, agegrp, accident_type, bootstrap_iteration,
                seed=seed
            )
            if k_opt == 0:
                log_message("SKIP", "No features selected by RFECV", agegrp, accident_type, bootstrap_iteration)
                n_skipped += 1
                continue

            X_train_sel    = X_train[:, mask]
            X_test_sel     = X_test[:,  mask]
            feat_sel_names = np.array(feature_names_full)[mask].tolist()
            log_message("INFO", f"RFECV selected {k_opt} features", agegrp, accident_type, bootstrap_iteration, f"features={k_opt}")

            # --- Impute (fit on train only) ---
            n_missing_train = np.isnan(X_train_sel).sum()
            n_missing_test = np.isnan(X_test_sel).sum()
            log_message("INFO", f"Missing values before imputation: Train={n_missing_train}, Test={n_missing_test}",
                       agegrp, accident_type, bootstrap_iteration, f"train_missing={n_missing_train};test_missing={n_missing_test}")
            
            imputer_sel = SimpleImputer(strategy='median').fit(X_train_sel)
            X_train_imp = imputer_sel.transform(X_train_sel)
            X_test_imp  = imputer_sel.transform(X_test_sel)
            log_message("INFO", f"Imputed data: Train={X_train_imp.shape}, Test={X_test_imp.shape}", 
                       agegrp, accident_type, bootstrap_iteration, f"train_shape={X_train_imp.shape};test_shape={X_test_imp.shape}")

            # --- SMOTE ---
            class_counts = np.bincount(y_train.astype(int))
            log_message("INFO", f"Pre-SMOTE class counts: {class_counts}, minority={np.min(class_counts)}",
                       agegrp, accident_type, bootstrap_iteration, f"class_counts={class_counts.tolist()};minority={int(np.min(class_counts))}")
            
            if len(class_counts) < 2 or np.min(class_counts) < 2:
                log_message("SKIP", f"Insufficient minority samples for SMOTE: {class_counts}",
                           agegrp, accident_type, bootstrap_iteration, f"class_counts={class_counts.tolist()}")
                n_skipped += 1
                continue

            # k_neighbors = min(5, minority_count - 1): uses standard k=5 when minority
            # class is large enough, and automatically reduces for smaller classes.
            # SMOTE requires k_neighbors < minority_count, so this is always safe.
            minority_count = int(np.min(class_counts))
            k_neighbors    = min(5, minority_count - 1)
            # k_neighbors is always >= 1 here because minority_count >= 2 (checked above)
            if k_neighbors < 5:
                log_message("INFO",
                    f"SMOTE k_neighbors reduced to {k_neighbors} (minority class only has "
                    f"{minority_count} samples; standard k=5 would exceed class size)",
                    agegrp, accident_type, bootstrap_iteration,
                    f"k_neighbors={k_neighbors};minority_count={minority_count}")
            else:
                log_message("INFO", f"SMOTE k_neighbors={k_neighbors} (minority class: {minority_count})",
                           agegrp, accident_type, bootstrap_iteration,
                           f"k_neighbors={k_neighbors};minority_count={minority_count}")

            sm = SMOTE(random_state=seed, k_neighbors=k_neighbors)
            X_tr_res, y_tr_res = sm.fit_resample(X_train_imp, y_train)
            before_smote = np.bincount(y_train)
            after_smote = np.bincount(y_tr_res.astype(int))
            log_message("INFO", f"SMOTE: Before={before_smote} → After={after_smote}", 
                       agegrp, accident_type, bootstrap_iteration, f"before={before_smote.tolist()};after={after_smote.tolist()}")

            # --- Random Forest + GridSearchCV ---
            log_message("INFO", "Training RandomForest with GridSearchCV", agegrp, accident_type, bootstrap_iteration)
            grid_start = time.time()
            grid = GridSearchCV(
                RandomForestClassifier(random_state=seed),
                RF_PARAM_GRID,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
                scoring='f1', n_jobs=-1, refit=True,
            )
            grid.fit(X_tr_res, y_tr_res)
            grid_time = time.time() - grid_start
            best_model = grid.best_estimator_
            log_message("INFO", f"GridSearchCV completed in {grid_time:.1f}s, best score: {grid.best_score_:.4f}",
                       agegrp, accident_type, bootstrap_iteration, f"time={grid_time:.2f};best_score={grid.best_score_:.4f};n_fits={len(grid.cv_results_['params'])}")
            log_message("INFO", f"Best RF params: {grid.best_params_}", 
                       agegrp, accident_type, bootstrap_iteration, json.dumps(grid.best_params_))

            # --- SHAP (TreeSHAP) ---
            # Note: SHAP is computed on X_test_imp (imputed, NOT scaled).
            # RF does not require scaling; the SHAP values are therefore in the
            # original grey-matter volume space, making the direction interpretable:
            #   SHAP_MeanDir > 0 → larger volume → higher predicted crash probability
            #   SHAP_MeanDir < 0 → larger volume → lower predicted crash probability
            if RUN_SHAP:
                try:
                    log_message("INFO", f"Computing SHAP values for {len(y_test)} test samples", 
                               agegrp, accident_type, bootstrap_iteration, f"n_samples={len(y_test)}")
                    explainer  = shap_lib.TreeExplainer(best_model)
                    shap_vals  = explainer.shap_values(X_test_imp, check_additivity=False)
                    log_message("INFO", f"SHAP raw output type: {type(shap_vals)}", 
                               agegrp, accident_type, bootstrap_iteration, f"type={type(shap_vals).__name__}")
                    
                    # Binary RF returns [class_0_vals, class_1_vals]; take class 1 (crash +ve)
                    if isinstance(shap_vals, list):
                        shape0 = np.asarray(shap_vals[0]).shape
                        shape1 = np.asarray(shap_vals[1]).shape
                        log_message("INFO", f"SHAP returned list with {len(shap_vals)} elements", 
                                   agegrp, accident_type, bootstrap_iteration, f"n_elements={len(shap_vals)}")
                        log_message("INFO", f"Class 0 shape: {shape0}, Class 1 shape: {shape1}", 
                                   agegrp, accident_type, bootstrap_iteration, f"shape0={shape0};shape1={shape1}")
                        sv = shap_vals[1]  # positive class
                    else:
                        sv = shap_vals
                    
                    # sv should be shape (n_test_samples, n_selected_features)
                    sv = np.asarray(sv)
                    log_message("INFO", f"SHAP values shape: {sv.shape} (expected: {len(y_test)} × {len(feat_sel_names)})", 
                               agegrp, accident_type, bootstrap_iteration, f"actual={sv.shape};expected=({len(y_test)},{len(feat_sel_names)})")
                    
                    # Handle 3D array case: (n_samples, n_features, n_classes)
                    if sv.ndim == 3:
                        if sv.shape[2] == 2:
                            log_message("INFO", f"SHAP is 3D array, extracting positive class [:, :, 1]", 
                                       agegrp, accident_type, bootstrap_iteration, f"original_shape={sv.shape}")
                            sv = sv[:, :, 1]  # Extract positive class (crash)
                            log_message("INFO", f"SHAP after extraction: {sv.shape}", 
                                       agegrp, accident_type, bootstrap_iteration, f"new_shape={sv.shape}")
                        else:
                            raise ValueError(f"SHAP 3D array has unexpected class dimension: {sv.shape[2]}")
                    
                    # Verify final shape is correct
                    if sv.ndim != 2:
                        raise ValueError(f"SHAP values have unexpected dimensions after processing: {sv.shape}")
                    if sv.shape[1] != len(feat_sel_names):
                        raise ValueError(f"SHAP feature count ({sv.shape[1]}) != selected features ({len(feat_sel_names)})")
                    
                    # Compute statistics across samples (axis=0)
                    shap_mean_abs = np.mean(np.abs(sv), axis=0)  # shape: (n_features,)
                    shap_mean_dir = np.mean(sv, axis=0)          # shape: (n_features,)
                    shap_std_abs  = np.std(np.abs(sv), axis=0)   # shape: (n_features,)
                    log_message("INFO", f"SHAP stats computed: MeanAbs={shap_mean_abs.shape}, MeanDir={shap_mean_dir.shape}", 
                               agegrp, accident_type, bootstrap_iteration, f"shapes={shap_mean_abs.shape}")
                    
                    top3 = sorted(zip(feat_sel_names, shap_mean_abs), key=lambda x: x[1], reverse=True)[:3]
                    top3_str = ", ".join([f"{name}={val:.4f}" for name, val in top3])
                    log_message("INFO", f"Top 3 features by |SHAP|: {top3_str}", 
                               agegrp, accident_type, bootstrap_iteration, json.dumps([{"feature": n, "shap": float(v)} for n, v in top3]))

                    pd.DataFrame({
                        "AgeGroup":       [agegrp]              * len(feat_sel_names),
                        "Accident":       [accident_type]       * len(feat_sel_names),
                        "Bootstrap":      [bootstrap_iteration] * len(feat_sel_names),
                        "Feature":        feat_sel_names,
                        "SHAP_MeanAbs":   shap_mean_abs.tolist(),
                        "SHAP_MeanDir":   shap_mean_dir.tolist(),
                        "SHAP_StdAbs":    shap_std_abs.tolist(),
                        "n_test_samples": [len(y_test)]         * len(feat_sel_names),
                    }).to_csv(shap_file, mode='a', header=False, index=False, encoding='utf-8-sig')
                    log_message("SUCCESS", f"SHAP values saved for {len(feat_sel_names)} features", 
                               agegrp, accident_type, bootstrap_iteration, f"n_features={len(feat_sel_names)}")

                except Exception as e:
                    tb_str = traceback.format_exc()
                    log_message("WARN", f"SHAP computation failed: {e}", 
                               agegrp, accident_type, bootstrap_iteration, tb_str[:500])

            # --- Evaluate on test set ---
            # CV-F1 comes from GridSearchCV's own internal CV (on the SMOTE-augmented
            # training data). This avoids a second, redundant cross_val_score call on
            # the same SMOTE data, which would give identical (and optimistically biased)
            # results anyway.
            log_message("INFO", "Evaluating model performance", agegrp, accident_type, bootstrap_iteration)
            cv_mean = float(grid.best_score_)
            cv_std  = float(np.std(
                grid.cv_results_['split0_test_score'][grid.best_index_:]
                if 'split0_test_score' in grid.cv_results_
                else [grid.best_score_]
            ))
            # More robust: compute SD from the per-fold scores stored by GridSearchCV
            fold_keys = [k for k in grid.cv_results_ if k.startswith('split') and k.endswith('_test_score')]
            if fold_keys:
                fold_scores_best = np.array([grid.cv_results_[k][grid.best_index_] for k in fold_keys])
                cv_std = float(np.std(fold_scores_best, ddof=1))

            y_tr_pred  = best_model.predict(X_tr_res)
            y_te_pred  = best_model.predict(X_test_imp)
            y_te_proba = best_model.predict_proba(X_test_imp)[:, 1]
            train_dist = np.bincount(y_tr_pred.astype(int))
            test_dist = np.bincount(y_te_pred.astype(int))
            log_message("INFO", f"Predictions: Train class dist={train_dist}, Test class dist={test_dist}", 
                       agegrp, accident_type, bootstrap_iteration, f"train={train_dist.tolist()};test={test_dist.tolist()}")
            log_message("INFO", f"Test probabilities: min={y_te_proba.min():.4f}, max={y_te_proba.max():.4f}, mean={y_te_proba.mean():.4f}, median={np.median(y_te_proba):.4f}",
                       agegrp, accident_type, bootstrap_iteration, 
                       f"min={y_te_proba.min():.4f};max={y_te_proba.max():.4f};mean={y_te_proba.mean():.4f};median={np.median(y_te_proba):.4f}")

            if len(np.unique(y_te_pred)) < 2:
                log_message("SKIP", f"Only one predicted class in test set: {np.unique(y_te_pred)}, proba range: [{y_te_proba.min():.4f}, {y_te_proba.max():.4f}]",
                           agegrp, accident_type, bootstrap_iteration, 
                           f"unique_pred={np.unique(y_te_pred).tolist()};proba_min={y_te_proba.min():.4f};proba_max={y_te_proba.max():.4f}")
                n_skipped += 1
                continue

            train_acc  = accuracy_score(y_tr_res,  y_tr_pred)
            train_prec = precision_score(y_tr_res,  y_tr_pred,  zero_division=0)
            train_rec  = recall_score(y_tr_res,     y_tr_pred,  zero_division=0)
            train_f1   = f1_score(y_tr_res,         y_tr_pred,  zero_division=0)
            train_roc  = (roc_auc_score(y_tr_res, best_model.predict_proba(X_tr_res)[:, 1])
                          if len(np.unique(y_tr_res)) > 1 else np.nan)
            tr_tp, tr_fp, tr_tn, tr_fn = calculate_confusion_metrics(y_tr_res, y_tr_pred)

            test_acc   = accuracy_score(y_test,  y_te_pred)
            test_prec  = precision_score(y_test,  y_te_pred,  zero_division=0)
            test_rec   = recall_score(y_test,     y_te_pred,  zero_division=0)
            test_f1    = f1_score(y_test,         y_te_pred,  zero_division=0)
            test_roc   = (roc_auc_score(y_test, y_te_proba)
                          if len(np.unique(y_test)) > 1 else np.nan)
            # Per-bootstrap PR-AUC (consistent with how ROC-AUC is computed, so
            # Table 2/6 can report mean±SD across bootstraps for both metrics)
            try:
                if len(np.unique(y_test)) > 1:
                    _prec, _rec, _ = precision_recall_curve(y_test, y_te_proba)
                    test_pr_auc = float(auc(_rec, _prec))
                else:
                    test_pr_auc = np.nan
            except Exception:
                test_pr_auc = np.nan
            te_tp, te_fp, te_tn, te_fn = calculate_confusion_metrics(y_test, y_te_pred)
            
            # Warn about suspicious results
            if test_f1 < 0.3:
                log_message("WARN", f"Low F1 score detected: {test_f1:.4f}", agegrp, accident_type, bootstrap_iteration, f"f1={test_f1:.4f}")
            if test_roc < 0.6:
                log_message("WARN", f"Low ROC-AUC detected: {test_roc:.4f}", agegrp, accident_type, bootstrap_iteration, f"roc_auc={test_roc:.4f}")
            if te_fn / (te_fn + te_tp + 1e-10) > 0.7:  # High false negative rate
                log_message("WARN", f"High false negative rate: FN={te_fn}, TP={te_tp}", 
                           agegrp, accident_type, bootstrap_iteration, f"fn={te_fn};tp={te_tp};fn_rate={te_fn/(te_fn+te_tp+1e-10):.3f}")

            # --- Save trained model for generalization studies ---
            model_filename = f"model_{agegrp}_{accident_type}_boot{bootstrap_iteration:02d}.pkl"
            model_path = os.path.join(models_dir, model_filename)
            
            model_artifact = {
                'model': best_model,
                'imputer': imputer_sel,
                'feature_names': feat_sel_names,
                'rfecv_support': mask,
                'rfecv_ranking': rfecv_obj.ranking_ if hasattr(rfecv_obj, 'ranking_') else None,
                'n_features_optimal': k_opt,
                'metadata': {
                    'age_group': agegrp,
                    'accident_type': accident_type,
                    'bootstrap_iteration': bootstrap_iteration,
                    'seed': seed,
                    'test_f1': float(test_f1),
                    'test_roc_auc': float(test_roc),
                    'test_pr_auc': float(test_pr_auc) if not np.isnan(test_pr_auc) else None,
                    'cv_f1_mean': float(cv_mean),
                    'cv_f1_std': float(cv_std),
                    'train_size': len(y_train),
                    'test_size': len(y_test),
                    'smote_k_neighbors': k_neighbors,
                    'grid_best_params': grid.best_params_,
                }
            }
            
            joblib.dump(model_artifact, model_path, compress=3)
            log_message("SUCCESS", f"Model saved: {model_filename} (size: {os.path.getsize(model_path)/1024:.1f} KB)",
                       agegrp, accident_type, bootstrap_iteration, f"path={model_path};size_kb={os.path.getsize(model_path)/1024:.1f}")

            # --- Save per-run outputs ---
            pd.DataFrame([{
                "AgeGroup": agegrp, "Accident": accident_type, "Bootstrap": bootstrap_iteration,
                "best_params": json.dumps(grid.best_params_),
                "cv_best_score_mean": cv_mean, "cv_best_score_std": cv_std,
            }]).to_csv(mdl_cv_file, mode='a', header=False, index=False, encoding='utf-8-sig')

            pd.DataFrame([{
                "AgeGroup": agegrp, "Accident": accident_type, "Bootstrap": bootstrap_iteration,
                "Train_Acc": train_acc, "Train_Prec": train_prec, "Train_Rec": train_rec,
                "Train_F1": train_f1, "Train_ROC_AUC": train_roc,
                "Train_TP": tr_tp, "Train_FP": tr_fp, "Train_TN": tr_tn, "Train_FN": tr_fn,
                "Test_Acc": test_acc, "Test_Prec": test_prec, "Test_Rec": test_rec,
                "Test_F1": test_f1, "Test_ROC_AUC": test_roc, "Test_PR_AUC": test_pr_auc,
                "Test_TP": te_tp, "Test_FP": te_fp, "Test_TN": te_tn, "Test_FN": te_fn,
                "Train_Count_0": int(np.sum(y_tr_res == 0)), "Train_Count_1": int(np.sum(y_tr_res == 1)),
                "Test_Count_0":  int(np.sum(y_test  == 0)), "Test_Count_1":  int(np.sum(y_test  == 1)),
            }]).to_csv(metrics_file, mode='a', header=False, index=False, encoding='utf-8-sig')

            pd.DataFrame({
                "AgeGroup":  [agegrp]              * len(ids_test),
                "Accident":  [accident_type]       * len(ids_test),
                "Bootstrap": [bootstrap_iteration] * len(ids_test),
                "SubjectID": ids_test,
                "y_true":    y_test,
                "p_hat":     y_te_proba,
                "threshold": [DEFAULT_THRESHOLD]   * len(ids_test),
            }).to_csv(preds_file, mode='a', header=False, index=False, encoding='utf-8-sig')

            pd.DataFrame({"Selected_Features": feat_sel_names}).to_csv(
                os.path.join(sel_dir, f"selected_features_{agegrp}_{accident_type}_boot{bootstrap_iteration}_{current_dt}.csv"),
                index=False, encoding='utf-8-sig'
            )

            # --- Track completion ---
            n_completed += 1
            pr_str = f"{test_pr_auc:.3f}" if not np.isnan(test_pr_auc) else "n/a"
            log_message("SUCCESS",
                f"Run completed: k={k_opt} | Test F1={test_f1:.3f} | ROC-AUC={test_roc:.3f} | "
                f"PR-AUC={pr_str} | GridCV-F1={cv_mean:.3f}+/-{cv_std:.3f}",
                agegrp, accident_type, bootstrap_iteration,
                f"k_features={k_opt};test_f1={test_f1:.4f};test_roc_auc={test_roc:.4f};"
                f"test_pr_auc={test_pr_auc:.4f};cv_f1_mean={cv_mean:.4f};cv_f1_std={cv_std:.4f}")
            print(f"  k={k_opt} | F1={test_f1:.3f} | ROC-AUC={test_roc:.3f} | PR-AUC={pr_str} | GridCV-F1={cv_mean:.3f}+/-{cv_std:.3f}")

print("\n" + "=" * 70)
print(f"Main loop done -- completed={n_completed}, skipped={n_skipped}")
print("=" * 70)


# ============================================================
# 9. END-OF-RUN ANALYSES: calibration, PR, DCA
# ============================================================

calib_summary_file = os.path.join(calib_dir, f"calibration_summary_{current_dt}.csv")

if RUN_END_ANALYSES and os.path.isfile(preds_file):
    print("\nRunning post-loop analyses (calibration / PR / DCA)...")
    preds    = pd.read_csv(preds_file)
    cal_rows = []

    for agegrp, acc in sorted(
        preds[["AgeGroup", "Accident"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        df_sub = preds[(preds["AgeGroup"] == agegrp) & (preds["Accident"] == acc)]
        y      = df_sub["y_true"].values.astype(int)
        p      = df_sub["p_hat"].values.astype(float)

        # Calibration (with error handling for LOWESS hangs)
        print(f"  Computing calibration for {agegrp} {acc}...")
        try:
            cal = compute_calibration(y, p)
        except Exception as e:
            print(f"  [WARN] Calibration failed for {agegrp} {acc}: {e}")
            # Use fallback with minimal calibration metrics
            cal = {
                "brier": float(np.mean((p - y) ** 2)),
                "mace": np.nan, "ici": np.nan, "e50": np.nan, "e90": np.nan,
                "n": len(y), "mean_pred": float(np.mean(p)), "mean_obs": float(np.mean(y)),
                "n_bins": 0,
                "alpha": np.nan, "beta": np.nan,
                "alpha_ci": (np.nan, np.nan), "beta_ci": (np.nan, np.nan),
                "reliability": pd.DataFrame(),
            }
        rel = cal["reliability"].copy()
        if len(rel) > 0:
            rel["AgeGroup"] = agegrp
            rel["Accident"] = acc
            rel.to_csv(
                os.path.join(calib_dir, f"calibration_reliability_{agegrp}_{acc}_{current_dt}.csv"),
                index=False, encoding='utf-8-sig'
            )
        cal_rows.append({
            "AgeGroup":         agegrp, "Accident":   acc,
            "N":                cal["n"],
            "Brier":            cal["brier"],
            "MACE":             cal["mace"],
            "ICI":              cal["ici"],
            "E50":              cal["e50"],
            "E90":              cal["e90"],
            "Mean_Pred":        cal["mean_pred"],
            "Mean_Obs":         cal["mean_obs"],
            "N_bins":           cal["n_bins"],
            "Cal_intercept":    cal["alpha"],
            "Cal_intercept_lo": cal["alpha_ci"][0],
            "Cal_intercept_hi": cal["alpha_ci"][1],
            "Cal_slope":        cal["beta"],
            "Cal_slope_lo":     cal["beta_ci"][0],
            "Cal_slope_hi":     cal["beta_ci"][1],
        })

        # PR curve
        pr_df, pr_auc_val = compute_pr(y, p)
        pr_df["AgeGroup"] = agegrp
        pr_df["Accident"] = acc
        pr_df.to_csv(
            os.path.join(pr_dir, f"pr_curve_{agegrp}_{acc}_{current_dt}.csv"),
            index=False, encoding='utf-8-sig'
        )

        # ROC curve (pooled across bootstraps — same denominator as calibration/DCA)
        if len(np.unique(y)) > 1:
            fpr_v, tpr_v, thr_v = roc_curve(y, p)
            roc_curve_df = pd.DataFrame({"fpr": fpr_v, "tpr": tpr_v, "threshold": thr_v})
            roc_curve_df["AgeGroup"] = agegrp
            roc_curve_df["Accident"] = acc
            roc_curve_df.to_csv(
                os.path.join(roc_dir, f"roc_curve_{agegrp}_{acc}_{current_dt}.csv"),
                index=False, encoding='utf-8-sig'
            )

        # DCA
        dca_df = compute_dca(y, p)
        dca_df["AgeGroup"] = agegrp
        dca_df["Accident"] = acc
        dca_df.to_csv(
            os.path.join(dca_dir, f"dca_curve_{agegrp}_{acc}_{current_dt}.csv"),
            index=False, encoding='utf-8-sig'
        )

    pd.DataFrame(cal_rows).to_csv(calib_summary_file, index=False, encoding='utf-8-sig')
    print(f"  Calibration summary: {calib_summary_file}")
    print("Post-loop analyses complete.")


# ============================================================
# 10. SHAP AGGREGATION
# ============================================================

shap_overall_file  = os.path.join(shap_dir, f"shap_overall_summary_{current_dt}.csv")
shap_by_age_file   = os.path.join(shap_dir, f"shap_by_age_{current_dt}.csv")
shap_by_crash_file = os.path.join(shap_dir, f"shap_by_crash_{current_dt}.csv")

_shap_data_ok = False  # set True only if SHAP aggregation succeeds with sufficient data

if RUN_SHAP and os.path.isfile(shap_file):
    print("\nAggregating SHAP values...")
    shap_df = pd.read_csv(shap_file)

    # Guard: skip SHAP aggregation if the shap_values file looks incomplete
    # (e.g. destroyed by a previous resume bug). A complete run should have
    # thousands of rows (one per feature per bootstrap per cell).
    _min_shap_rows = 500
    _shap_data_ok = len(shap_df) >= _min_shap_rows
    if not _shap_data_ok:
        print(f"  [WARN] shap_values has only {len(shap_df)} rows (expected >{_min_shap_rows}).")
        print(f"         File may be damaged. Skipping SHAP aggregation to preserve existing summaries.")
        print(f"         Restore shap_values from backup and re-run to fix.")
    elif len(shap_df) > 0:
        # --- Overall (all age groups, all crash types) ---
        shap_overall = (
            shap_df.groupby("Feature")
            .agg(
                SHAP_MeanAbs_mean=("SHAP_MeanAbs", "mean"),
                SHAP_MeanAbs_std =("SHAP_MeanAbs", "std"),
                SHAP_MeanDir_mean=("SHAP_MeanDir", "mean"),
                SHAP_MeanDir_std =("SHAP_MeanDir", "std"),
                n_entries        =("Bootstrap",    "count"),
            )
            .reset_index()
            .sort_values("SHAP_MeanAbs_mean", ascending=False)
        )
        shap_overall.to_csv(shap_overall_file, index=False, encoding='utf-8-sig')

        # --- By age group (All.Tct only) ---
        shap_by_age = (
            shap_df[shap_df["Accident"] == "AccidentAll"]
            .groupby(["AgeGroup", "Feature"])
            .agg(
                SHAP_MeanAbs_mean=("SHAP_MeanAbs", "mean"),
                SHAP_MeanDir_mean=("SHAP_MeanDir", "mean"),
                n_entries        =("Bootstrap",    "count"),
            )
            .reset_index()
        )
        shap_by_age.to_csv(shap_by_age_file, index=False, encoding='utf-8-sig')

        # --- By crash type (All age groups combined) ---
        shap_by_crash = (
            shap_df.groupby(["Accident", "Feature"])
            .agg(
                SHAP_MeanAbs_mean=("SHAP_MeanAbs", "mean"),
                SHAP_MeanDir_mean=("SHAP_MeanDir", "mean"),
            )
            .reset_index()
        )
        shap_by_crash.to_csv(shap_by_crash_file, index=False, encoding='utf-8-sig')

        print(f"  Top 5 features by SHAP importance:")
        top5 = shap_overall[~shap_overall["Feature"].isin(["Age", "Sex", "AvgDriveKM"])].head(5)
        for _, r in top5.iterrows():
            direction = "larger→higher risk" if r["SHAP_MeanDir_mean"] > 0 else "larger→lower risk"
            print(f"    {r['Feature'][:50]:50s}  |SHAP|={r['SHAP_MeanAbs_mean']:.4f}  ({direction})")
        _shap_data_ok = True
    else:
        print("  [WARN] shap_values CSV is empty -- SHAP aggregation skipped.")


# ============================================================
# 11. TABLE EXPORT  (manuscript tables T2-T8)
# ============================================================

def export_manuscript_tables():
    """
    Export formatted data for all manuscript tables.
    Outputs both .csv (for reference) and .xlsx (for manuscript use).
    """
    print("\nExporting manuscript tables...")

    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; table export skipped.")
        return

    metrics = pd.read_csv(metrics_file)
    # preds CSV is no longer needed here: PR-AUC is now read from the per-bootstrap
    # Test_PR_AUC column in metrics, keeping it consistent with how ROC-AUC is reported.

    age_order  = ['30-40', '40-50', '50-60', '60-70', '30-70']
    acc_order  = ['Accident01', 'Accident02', 'Accident03', 'Accident04',
                  'Accident05', 'Accident06', 'AccidentAll']

    def _pr_auc_per_boot(df_metrics, agegrp, acc):
        """
        Return mean ± SD of per-bootstrap PR-AUC from the metrics CSV.
        This is consistent with how ROC-AUC is reported (per-bootstrap average).
        The old approach computed PR-AUC on pooled predictions, which is different
        in kind and could not be compared directly to per-bootstrap ROC-AUC.
        """
        sub = df_metrics[(df_metrics["AgeGroup"] == agegrp) & (df_metrics["Accident"] == acc)]
        if len(sub) == 0 or "Test_PR_AUC" not in sub.columns:
            return np.nan, np.nan
        vals = sub["Test_PR_AUC"].dropna()
        if len(vals) == 0:
            return np.nan, np.nan
        return float(vals.mean()), float(vals.std())

    # -- Table 2: Overall performance for All.Tct by age group --
    t2_rows = []
    for ag in age_order:
        sub = metrics[(metrics["AgeGroup"] == ag) & (metrics["Accident"] == "AccidentAll")]
        if len(sub) == 0:
            continue
        pr_mean, pr_sd = _pr_auc_per_boot(metrics, ag, "AccidentAll")
        pr_str = f"{pr_mean:.3f} +/- {pr_sd:.3f}" if not np.isnan(pr_mean) else "-"
        t2_rows.append({
            "Age Group":    AGE_LABELS.get(ag, ag),
            "Accuracy":     f"{sub['Test_Acc'].mean():.3f} ± {sub['Test_Acc'].std():.3f}",
            "Precision":    f"{sub['Test_Prec'].mean():.3f} ± {sub['Test_Prec'].std():.3f}",
            "Recall":       f"{sub['Test_Rec'].mean():.3f} ± {sub['Test_Rec'].std():.3f}",
            "F1-Score":     f"{sub['Test_F1'].mean():.3f} ± {sub['Test_F1'].std():.3f}",
            "ROC-AUC":      f"{sub['Test_ROC_AUC'].mean():.3f} ± {sub['Test_ROC_AUC'].std():.3f}",
            "PR-AUC":       pr_str,
            "N boots":      len(sub),
        })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(os.path.join(tab_dir,  "Table2_overall_performance.csv"),   index=False)
    t2.to_excel(os.path.join(tab_dir, "Table2_overall_performance.xlsx"),  index=False)

    # -- Table 3: ROC-AUC matrix (age × crash type, mean ± SD) --
    # Rows = 5 age groups (including pooled 30-69); columns = 7 crash types.
    # Each cell: mean±SD of Test_ROC_AUC across bootstrap test-set evaluations.
    t3_rows = []
    for ag in age_order:  # all 5 age groups including 30-70 pooled
        row: dict = {"Age Group": AGE_LABELS.get(ag, ag)}
        for acc in acc_order:
            sub = metrics[(metrics["AgeGroup"] == ag) & (metrics["Accident"] == acc)]
            if len(sub) == 0:
                row[CRASH_LABELS_SHORT.get(acc, acc)] = "-"
            else:
                row[CRASH_LABELS_SHORT.get(acc, acc)] = (
                    f"{sub['Test_ROC_AUC'].mean():.3f}±{sub['Test_ROC_AUC'].std():.3f}"
                )
        t3_rows.append(row)
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(os.path.join(tab_dir,  "Table3_ROC_AUC_matrix.csv"),   index=False)
    t3.to_excel(os.path.join(tab_dir, "Table3_ROC_AUC_matrix.xlsx"),  index=False)

    # -- Table 6: PR-AUC matrix (age × crash type) — per-bootstrap mean --
    t6_rows = []
    for ag in age_order:  # all 5 age groups including 30-70 pooled
        row: dict = {"Age Group": AGE_LABELS.get(ag, ag)}
        for acc in acc_order:
            val, _ = _pr_auc_per_boot(metrics, ag, acc)
            row[CRASH_LABELS_SHORT.get(acc, acc)] = f"{val:.3f}" if not np.isnan(val) else "-"
        t6_rows.append(row)
    t6 = pd.DataFrame(t6_rows)
    t6.to_csv(os.path.join(tab_dir,  "Table6_PR_AUC_matrix.csv"),   index=False)
    t6.to_excel(os.path.join(tab_dir, "Table6_PR_AUC_matrix.xlsx"),  index=False)

    # -- Table 7: Cohen's d effect sizes between age groups (All.Tct) --
    age_groups = ['30-40', '40-50', '50-60', '60-70']
    t7_rows = []
    for i, ag1 in enumerate(age_groups):
        for ag2 in age_groups[i + 1:]:
            roc_a = metrics[(metrics["AgeGroup"] == ag1) & (metrics["Accident"] == "AccidentAll")]["Test_ROC_AUC"].values
            roc_b = metrics[(metrics["AgeGroup"] == ag2) & (metrics["Accident"] == "AccidentAll")]["Test_ROC_AUC"].values
            f1_a  = metrics[(metrics["AgeGroup"] == ag1) & (metrics["Accident"] == "AccidentAll")]["Test_F1"].values
            f1_b  = metrics[(metrics["AgeGroup"] == ag2) & (metrics["Accident"] == "AccidentAll")]["Test_F1"].values
            d_roc = cohen_d(roc_a, roc_b)
            d_f1  = cohen_d(f1_a,  f1_b)
            t7_rows.append({
                "Comparison":           f"{AGE_LABELS.get(ag1, ag1)} vs {AGE_LABELS.get(ag2, ag2)}",
                "Cohen's d (ROC-AUC)":  round(d_roc, 3) if not np.isnan(d_roc) else "-",
                "Cohen's d (F1-Score)": round(d_f1, 3)  if not np.isnan(d_f1)  else "-",
            })
    t7 = pd.DataFrame(t7_rows)
    t7.to_csv(os.path.join(tab_dir,  "Table7_effect_sizes.csv"),   index=False)
    t7.to_excel(os.path.join(tab_dir, "Table7_effect_sizes.xlsx"),  index=False)

    # -- Table 8: Calibration metrics (All.Tct by age group) --
    if os.path.isfile(calib_summary_file):
        cal_df = pd.read_csv(calib_summary_file)
        t8_sub = cal_df[cal_df["Accident"] == "AccidentAll"].copy()
        t8_sub["Age Group"] = t8_sub["AgeGroup"].map(AGE_LABELS)
        t8_cols = ["Age Group", "N", "Brier", "MACE",
                   "Cal_intercept", "Cal_intercept_lo", "Cal_intercept_hi",
                   "Cal_slope",     "Cal_slope_lo",     "Cal_slope_hi",
                   "ICI", "E50", "E90"]
        t8 = t8_sub[[c for c in t8_cols if c in t8_sub.columns]]
        t8.to_csv(os.path.join(tab_dir,  "Table8_calibration.csv"),   index=False)
        t8.to_excel(os.path.join(tab_dir, "Table8_calibration.xlsx"),  index=False)

    # -- Table 4: Top 15 neuroanatomical predictors + SHAP --
    sel_combined = os.path.join(sel_dir, "combined_rfecv_selection.csv")
    if os.path.isfile(sel_combined):
        sel_df      = pd.read_csv(sel_combined)
        all_features = []
        for _, sel_row in sel_df.iterrows():
            all_features.extend(json.loads(sel_row["Selected_Features"]))
        total_runs  = len(sel_df)
        counter     = Counter(all_features)

        brain_features = [
            (f, c) for f, c in counter.most_common(100)
            if f not in ["Age", "Sex", "AvgDriveKM"]
        ][:15]

        t4_rows = []
        for feat, cnt in brain_features:
            sel_freq = cnt / total_runs * 100
            row_data = {
                "Feature":                   feat,
                "Selection Frequency (%)":   round(sel_freq, 1),
                "SHAP Mean |value|":         np.nan,
                "SHAP Mean direction":       np.nan,
                "Direction":                 "-",
            }

            if _shap_data_ok and os.path.isfile(shap_overall_file):
                shap_overall = pd.read_csv(shap_overall_file)
                match = shap_overall[shap_overall["Feature"] == feat]
                if len(match) > 0:
                    shap_abs = match["SHAP_MeanAbs_mean"].values[0]
                    shap_dir = match["SHAP_MeanDir_mean"].values[0]
                    row_data["SHAP Mean |value|"]   = round(float(shap_abs), 5)
                    row_data["SHAP Mean direction"] = round(float(shap_dir), 5)
                    row_data["Direction"] = (
                        "larger→higher risk" if shap_dir > 0 else "larger→lower risk"
                    )
            t4_rows.append(row_data)

        t4 = pd.DataFrame(t4_rows)
        t4.to_csv(os.path.join(tab_dir,  "Table4_top15_predictors.csv"),   index=False)
        t4.to_excel(os.path.join(tab_dir, "Table4_top15_predictors.xlsx"),  index=False)

    # -- Table 5: DCA summary (net benefit at key thresholds) --
    key_thresholds = [0.01, 0.05, 0.10, 0.20, 0.50]
    t5_rows = []
    for ag in age_order:  # all 5 age groups including 30-70 pooled
        dca_f = os.path.join(dca_dir, f"dca_curve_{ag}_AccidentAll_{current_dt}.csv")
        if not os.path.isfile(dca_f):
            continue
        dca_sub = pd.read_csv(dca_f)
        row = {"Age Group": AGE_LABELS.get(ag, ag)}
        for t in key_thresholds:
            match = dca_sub[np.isclose(dca_sub["threshold"], t, atol=0.001)]
            if len(match) > 0:
                row[f"NB at t={t}"] = round(float(match["NB_model"].values[0]), 4)
            else:
                row[f"NB at t={t}"] = "-"
        t5_rows.append(row)
    if t5_rows:
        t5 = pd.DataFrame(t5_rows)
        t5.to_csv(os.path.join(tab_dir,  "Table5_DCA_summary.csv"),   index=False)
        t5.to_excel(os.path.join(tab_dir, "Table5_DCA_summary.xlsx"),  index=False)

    print(f"  Tables exported to: {tab_dir}/")


export_manuscript_tables()


# ============================================================
# 11b. SUPPLEMENTARY TABLE EXPORT
# ============================================================

# Atlas abbreviation → anatomical domain (Hammers atlas ROI labels)
_ABBR_TO_DOMAIN = {
    # Frontal
    "GRe":   "Frontal", "SCA":   "Frontal", "SFG":   "Frontal", "MSFG":  "Frontal",
    "MFC":   "Frontal", "MFG":   "Frontal", "FRP":   "Frontal", "MPrG":  "Frontal",
    "SMC":   "Frontal", "PrG":   "Frontal", "FO":    "Frontal", "AOrG":  "Frontal",
    "LOrG":  "Frontal", "MOrG":  "Frontal", "POrG":  "Frontal", "OpIFG": "Frontal",
    "OrIFG": "Frontal", "TrIFG": "Frontal",
    # Parietal
    "PCu":   "Parietal", "SMG":  "Parietal", "SPL":  "Parietal", "AnG":  "Parietal",
    "PoG":   "Parietal", "MPoG": "Parietal", "PO":   "Parietal",
    # Temporal
    "MTG":   "Temporal", "STG":  "Temporal", "ITG":  "Temporal", "TTG":  "Temporal",
    "TMP":   "Temporal", "PT":   "Temporal", "PHG":  "Temporal", "FuG":  "Temporal",
    "OFuG":  "Temporal", "CO":   "Temporal", "Ent":  "Temporal",
    # Occipital
    "MOG":   "Occipital", "SOG": "Occipital", "IOG": "Occipital", "OCP": "Occipital",
    "Calc":  "Occipital", "LiG": "Occipital", "Cun": "Occipital",
    # Cingulate
    "MCgG":  "Cingulate", "ACgG": "Cingulate", "PCgG": "Cingulate",
    # Insula
    "AIns":  "Insula", "PIns": "Insula",
    # Other (planum polare is classified separately from planum temporale)
    "PP":    "Other",
}


def get_brain_domain(feature_name):
    """Map a feature name to its anatomical domain using atlas abbreviations."""
    if feature_name in ("Age", "Sex", "AvgDriveKM"):
        return "Demographic"
    if "Basal Forebrain" in feature_name:
        return "Other"
    parts    = feature_name.split()
    abbr_idx = 1 if (parts and parts[0] in ("Right", "Left")) else 0
    if abbr_idx < len(parts):
        abbr = parts[abbr_idx]
        if abbr in _ABBR_TO_DOMAIN:
            return _ABBR_TO_DOMAIN[abbr]
    return "Other"


def export_supplementary_tables():
    """
    Generate all supplementary data tables (ST1–ST12, excluding static ST11).

    ST1   Bootstrap success rates (age × crash type)
    ST2   Pairwise effect sizes (Cohen's d, F1 + ROC-AUC, with mean ± sd)
    ST3   Complete performance metrics (all age × crash combinations)
    ST4   PR-AUC matrix including pooled age group (30-69)
    ST5   Extended calibration for All.Tct (ICI, E50, E90, N)
    ST6   DCA peak net benefit and optimal threshold per age group
    ST8   Full RFECV selection frequencies for all 103+ features
    ST9   Calibration statistics for all age × crash combinations
    ST10  Confusion matrix components (TP/FP/TN/FN mean ± sd)
    ST12  Full calibration metrics for 30-39 age group by crash type
    """
    print("\nExporting supplementary tables...")

    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; supplementary table export skipped.")
        return

    metrics_s = pd.read_csv(metrics_file)
    # preds CSV no longer needed: PR-AUC is read from Test_PR_AUC in metrics_s
    cal_s     = pd.read_csv(calib_summary_file)  if os.path.isfile(calib_summary_file)  else pd.DataFrame()

    age_order_s = ['30-40', '40-50', '50-60', '60-70', '30-70']
    acc_order_s = ['Accident01', 'Accident02', 'Accident03', 'Accident04',
                   'Accident05', 'Accident06', 'AccidentAll']
    crash_lbl = {
        'Accident01': 'Tct.1', 'Accident02': 'Tct.2', 'Accident03': 'Tct.3',
        'Accident04': 'Tct.4', 'Accident05': 'Tct.5', 'Accident06': 'Tct.6',
        'AccidentAll': 'All.Tct',
    }

    def _fmt(mean, std):
        return f"{mean:.3f}±{std:.3f}"

    def _pr_auc(df_metrics, ag, acc):
        """Per-bootstrap mean PR-AUC from metrics CSV (consistent with ROC-AUC reporting)."""
        sub = df_metrics[(df_metrics["AgeGroup"] == ag) & (df_metrics["Accident"] == acc)]
        if len(sub) == 0 or "Test_PR_AUC" not in sub.columns:
            return np.nan
        vals = sub["Test_PR_AUC"].dropna()
        return float(vals.mean()) if len(vals) > 0 else np.nan

    def _save(df, stem):
        df.to_csv(  os.path.join(tab_dir, f"{stem}.csv"),  index=False)
        df.to_excel(os.path.join(tab_dir, f"{stem}.xlsx"), index=False)

    # ---- ST1: Bootstrap success rates (age × crash type) ----
    # Each cell = number of bootstrap iterations that completed (i.e. were not skipped
    # due to class imbalance or other checks) out of n_bootstraps attempted.
    # Column header format: "Crash type (n / n_bootstraps)"
    st1_rows = []
    for ag in age_order_s:
        st1_row: dict = {"Age Group": AGE_LABELS.get(ag, ag)}
        for acc in acc_order_s:
            n_ok  = len(metrics_s[(metrics_s["AgeGroup"] == ag) & (metrics_s["Accident"] == acc)])
            col   = f"{crash_lbl.get(acc, acc)} (/{n_bootstraps})"
            st1_row[col] = n_ok
        st1_rows.append(st1_row)

    _save(pd.DataFrame(st1_rows), "SupTable1_bootstrap_success")

    # ---- ST2: Pairwise effect sizes (F1 + ROC-AUC, with mean ± sd) ----
    age4     = ['30-40', '40-50', '50-60', '60-70']
    st2_rows = []
    for i, ag1 in enumerate(age4):
        for ag2 in age4[i + 1:]:
            for col, lbl in [("Test_F1", "F1"), ("Test_ROC_AUC", "ROC-AUC")]:
                a = metrics_s[
                    (metrics_s["AgeGroup"] == ag1) & (metrics_s["Accident"] == "AccidentAll")
                ][col].values
                b = metrics_s[
                    (metrics_s["AgeGroup"] == ag2) & (metrics_s["Accident"] == "AccidentAll")
                ][col].values
                d = cohen_d(a, b)
                if   np.isnan(d):  eff = "–"
                elif abs(d) < 0.2: eff = "Negligible"
                elif abs(d) < 0.5: eff = "Small"
                elif abs(d) < 0.8: eff = "Medium"
                else:              eff = "Large"
                st2_rows.append({
                    "Comparison":   f"{AGE_LABELS.get(ag1, ag1)} vs {AGE_LABELS.get(ag2, ag2)}",
                    "Metric":       lbl,
                    "Mean_1":       round(float(np.mean(a)), 3) if len(a) > 0 else np.nan,
                    "SD_1":         round(float(np.std(a, ddof=1)), 3) if len(a) > 1 else np.nan,
                    "Mean_2":       round(float(np.mean(b)), 3) if len(b) > 0 else np.nan,
                    "SD_2":         round(float(np.std(b, ddof=1)), 3) if len(b) > 1 else np.nan,
                    "Cohen's d":    round(d, 3) if not np.isnan(d) else "–",
                    "Effect Size":  eff,
                })
    _save(pd.DataFrame(st2_rows), "SupTable2_effect_sizes_extended")

    # ---- ST3: Complete performance metrics (all age × crash) ----
    st3_rows = []
    for ag in age_order_s:
        for acc in acc_order_s:
            sub = metrics_s[(metrics_s["AgeGroup"] == ag) & (metrics_s["Accident"] == acc)]
            if len(sub) == 0:
                continue
            pr = _pr_auc(metrics_s, ag, acc)
            st3_rows.append({
                "Age Group":  AGE_LABELS.get(ag, ag),
                "Crash Type": crash_lbl.get(acc, acc),
                "N (boots)":  len(sub),
                "Accuracy":   _fmt(sub["Test_Acc"].mean(),     sub["Test_Acc"].std()),
                "Precision":  _fmt(sub["Test_Prec"].mean(),    sub["Test_Prec"].std()),
                "Recall":     _fmt(sub["Test_Rec"].mean(),     sub["Test_Rec"].std()),
                "F1-Score":   _fmt(sub["Test_F1"].mean(),      sub["Test_F1"].std()),
                "ROC-AUC":    _fmt(sub["Test_ROC_AUC"].mean(), sub["Test_ROC_AUC"].std()),
                "PR-AUC":     f"{pr:.3f}" if not np.isnan(pr) else "–",
            })
    _save(pd.DataFrame(st3_rows), "SupTable3_complete_performance")

    # ---- ST4: PR-AUC matrix (all ages including pooled 30-69) — per-bootstrap mean ----
    st4_rows = []
    for ag in age_order_s:
        st4_row: dict = {"Age Group": AGE_LABELS.get(ag, ag)}
        for acc in acc_order_s:
            val = _pr_auc(metrics_s, ag, acc)
            st4_row[crash_lbl.get(acc, acc)] = f"{val:.3f}" if not np.isnan(val) else "–"
        st4_rows.append(st4_row)
    _save(pd.DataFrame(st4_rows), "SupTable4_PR_AUC_matrix")

    # ---- ST5: Extended calibration for All.Tct (ICI, E50, E90, N) ----
    if not cal_s.empty:
        sub5 = cal_s[cal_s["Accident"] == "AccidentAll"].copy()
        sub5["Age Group"] = sub5["AgeGroup"].map(AGE_LABELS)
        cols5 = ["Age Group", "N", "Brier", "MACE",
                 "Cal_intercept", "Cal_intercept_lo", "Cal_intercept_hi",
                 "Cal_slope",     "Cal_slope_lo",     "Cal_slope_hi",
                 "ICI", "E50", "E90"]
        _save(sub5[[c for c in cols5 if c in sub5.columns]], "SupTable5_calibration_extended")

    # ---- ST6: DCA peak net benefit and optimal threshold (All.Tct) ----
    st6_rows = []
    for ag in age_order_s:  # all 5 age groups including 30-70 pooled
        dca_f = os.path.join(dca_dir, f"dca_curve_{ag}_AccidentAll_{current_dt}.csv")
        if not os.path.isfile(dca_f):
            continue
        dca_sub = pd.read_csv(dca_f)
        if len(dca_sub) == 0:
            continue
        peak_nb    = float(dca_sub["NB_model"].max())
        opt_thresh = float(dca_sub.loc[dca_sub["NB_model"].idxmax(), "threshold"])
        st6_rows.append({
            "Age Group":         AGE_LABELS.get(ag, ag),
            "Peak NB (model)":   round(peak_nb,    4),
            "Optimal Threshold": round(opt_thresh, 3),
        })
    if st6_rows:
        _save(pd.DataFrame(st6_rows), "SupTable6_DCA_peak_NB")

    # ---- ST8: Full RFECV selection frequencies for all features ----
    sel_combined = os.path.join(sel_dir, "combined_rfecv_selection.csv")
    if os.path.isfile(sel_combined):
        sel_df = pd.read_csv(sel_combined)
        all_f  = []
        for _, sel_row in sel_df.iterrows():
            all_f.extend(json.loads(sel_row["Selected_Features"]))
        total_runs = len(sel_df)
        ctr = Counter(all_f)
        st8_rows = [
            {
                "Rank":       rank,
                "Feature":    feat,
                "Domain":     get_brain_domain(feat),
                "Count":      cnt,
                "Total Runs": total_runs,
                "Freq (%)":   round(cnt / total_runs * 100, 1),
                "Overall":    f"{cnt}/{total_runs} ({cnt/total_runs*100:.1f}%)",
            }
            for rank, (feat, cnt) in enumerate(ctr.most_common(), start=1)
        ]
        _save(pd.DataFrame(st8_rows), "SupTable8_RFECV_all_features")

    # ---- ST9: Calibration stats for all age × crash (N_bins, Mean_Pred, Mean_Obs, MACE) ----
    if not cal_s.empty:
        st9_rows = []
        for ag in age_order_s:
            for acc in acc_order_s:
                sub = cal_s[(cal_s["AgeGroup"] == ag) & (cal_s["Accident"] == acc)]
                if len(sub) == 0:
                    continue
                r = sub.iloc[0]
                entry = {
                    "Age Group":  AGE_LABELS.get(ag, ag),
                    "Crash Type": crash_lbl.get(acc, acc),
                }
                for col in ["N_bins", "Mean_Pred", "Mean_Obs", "MACE", "ICI", "E50", "E90"]:
                    val = r[col] if col in r.index else np.nan
                    entry[col] = round(float(val), 4) if not pd.isna(val) else "–"
                st9_rows.append(entry)
        if st9_rows:
            _save(pd.DataFrame(st9_rows), "SupTable9_calibration_all_combos")

    # ---- ST10: Confusion matrix (TP, FP, TN, FN mean ± sd) ----
    st10_rows = []
    for ag in age_order_s:
        for acc in acc_order_s:
            sub = metrics_s[(metrics_s["AgeGroup"] == ag) & (metrics_s["Accident"] == acc)]
            if len(sub) == 0:
                continue
            st10_rows.append({
                "Age Group":  AGE_LABELS.get(ag, ag),
                "Crash Type": crash_lbl.get(acc, acc),
                "N (boots)":  len(sub),
                "TP":         _fmt(sub["Test_TP"].mean(), sub["Test_TP"].std()),
                "FP":         _fmt(sub["Test_FP"].mean(), sub["Test_FP"].std()),
                "TN":         _fmt(sub["Test_TN"].mean(), sub["Test_TN"].std()),
                "FN":         _fmt(sub["Test_FN"].mean(), sub["Test_FN"].std()),
            })
    if st10_rows:
        _save(pd.DataFrame(st10_rows), "SupTable10_confusion_matrix")

    # ---- ST12: Full calibration for 30-39 age group by crash type ----
    if not cal_s.empty:
        sub12 = cal_s[cal_s["AgeGroup"] == "30-40"].copy()

        sub12["Crash Type"] = sub12["Accident"].map(crash_lbl)
        cols12 = ["Crash Type", "N", "Brier", "MACE",
                  "Cal_intercept", "Cal_intercept_lo", "Cal_intercept_hi",
                  "Cal_slope",     "Cal_slope_lo",     "Cal_slope_hi",
                  "ICI", "E50", "E90"]
        _save(sub12[[c for c in cols12 if c in sub12.columns]], "SupTable12_calibration_3039_by_crash")

    # ---- ST7: SHAP summary aggregated by age group × crash type ----
    # Each row = one (AgeGroup, Accident, Feature) combination.
    # Mean |SHAP| and Mean Direction are averaged across bootstrap iterations.
    # Positive direction = larger grey-matter volume → higher crash risk.
    if _shap_data_ok and os.path.isfile(shap_file):
        shap_s_df = pd.read_csv(shap_file)
        if len(shap_s_df) > 0:
            st7_parts = []
            for (ag, acc), grp in shap_s_df.groupby(["AgeGroup", "Accident"]):
                ag, acc = str(ag), str(acc)
                feat_agg = (
                    grp.groupby("Feature")
                    .agg(
                        SHAP_MeanAbs=("SHAP_MeanAbs", "mean"),
                        SHAP_MeanDir=("SHAP_MeanDir", "mean"),
                        SHAP_StdAbs =("SHAP_StdAbs",  "mean"),
                        n_bootstraps=("Bootstrap",    "count"),
                    )
                    .reset_index()
                    .sort_values("SHAP_MeanAbs", ascending=False)
                    .reset_index(drop=True)
                )
                feat_agg.insert(0, "Age Group",   AGE_LABELS.get(ag, ag))
                feat_agg.insert(1, "Crash Type",  CRASH_LABELS_SHORT.get(acc, acc))
                feat_agg["Direction"] = feat_agg["SHAP_MeanDir"].apply(
                    lambda v: "larger→higher risk" if v > 0 else "larger→lower risk"
                )
                st7_parts.append(feat_agg)
            if st7_parts:
                _save(pd.concat(st7_parts, ignore_index=True), "SupTable7_SHAP_by_age_crash")

    # ---- SupTable RFECV by cell: selection frequencies per age × crash ----
    # Complements ST8 (global) by showing which features are selected in each cell.
    sel_comb_st = os.path.join(sel_dir, "combined_rfecv_selection.csv")
    if os.path.isfile(sel_comb_st):
        sel_data_st = pd.read_csv(sel_comb_st)
        sel_data_st["AgeGroup"] = (
            sel_data_st["MinAge"].astype(str) + "-" + sel_data_st["MaxAge"].astype(str)
        )
        st_rfecv_rows = []
        for (ag, acc), grp in sel_data_st.groupby(["AgeGroup", "Accident"]):
            ag, acc = str(ag), str(acc)
            all_feats_cell = []
            for _, r in grp.iterrows():
                all_feats_cell.extend(json.loads(r["Selected_Features"]))
            n_boots_cell = len(grp)
            ctr_cell = Counter(all_feats_cell)
            for rank_i, (feat_i, cnt_i) in enumerate(ctr_cell.most_common(), start=1):
                st_rfecv_rows.append({
                    "Age Group":   AGE_LABELS.get(ag, ag),
                    "Crash Type":  crash_lbl.get(acc, acc),
                    "Rank":        rank_i,
                    "Feature":     feat_i,
                    "Domain":      get_brain_domain(feat_i),
                    "Count":       cnt_i,
                    "N Bootstraps": n_boots_cell,
                    "Freq (%)":    round(cnt_i / n_boots_cell * 100, 1),
                })
        if st_rfecv_rows:
            _save(pd.DataFrame(st_rfecv_rows), "SupTable_RFECV_by_cell")

    # ---- SupTable GridCV params: most-common hyperparameters per cell ----
    # Shows which hyperparameter combination GridSearchCV selected most often,
    # plus mean ± SD GridCV-F1 for each age × crash cell. Useful for methods reporting.
    if os.path.isfile(mdl_cv_file):
        cv_data_st = pd.read_csv(mdl_cv_file)
        param_rows = []
        for (ag, acc), grp in cv_data_st.groupby(["AgeGroup", "Accident"]):
            ag, acc = str(ag), str(acc)
            params_list = []
            for p_str in grp["best_params"].dropna():
                try:
                    params_list.append(json.loads(p_str))
                except Exception:
                    pass
            if not params_list:
                continue
            param_df = pd.DataFrame(params_list)
            row_p = {
                "Age Group":   AGE_LABELS.get(ag, ag),
                "Crash Type":  crash_lbl.get(acc, acc),
                "N Bootstraps": len(grp),
                "CV-F1 Mean":  round(float(grp["cv_best_score_mean"].mean()), 3),
                "CV-F1 SD":    round(float(grp["cv_best_score_mean"].std(ddof=1)), 3)
                               if len(grp) > 1 else np.nan,
            }
            for col_p in param_df.columns:
                mode_val = param_df[col_p].mode()
                row_p[f"mode_{col_p}"] = mode_val.values[0] if len(mode_val) > 0 else "–"
            param_rows.append(row_p)
        if param_rows:
            _save(pd.DataFrame(param_rows), "SupTable_GridCV_params")

    print(f"  Supplementary tables exported to: {tab_dir}/")


export_supplementary_tables()


# ============================================================
# 12. SHAP SUMMARY FIGURE
# ============================================================

def plot_shap_summary():
    """
    Two-panel SHAP summary figure (NC style):
      Panel (a): Top-20 features by Mean |SHAP|, bar coloured by direction
                 (red = positive = larger volume → higher crash risk)
                 (blue = negative = larger volume → lower crash risk)
      Panel (b): Mean SHAP direction per feature, stratified by age group (All.Tct),
                 displayed as a dot plot (scatter) with age-group colour coding.
    """
    if not _shap_data_ok:
        print("  [WARN] SHAP data incomplete; figure skipped (restore shap_values and re-run).")
        return
    if not os.path.isfile(shap_overall_file) or not os.path.isfile(shap_by_age_file):
        print("  [WARN] SHAP summary files not found; figure skipped.")
        return

    shap_overall = pd.read_csv(shap_overall_file)
    shap_by_age  = pd.read_csv(shap_by_age_file)

    # Exclude demographic variables from the figure
    brain_only = shap_overall[~shap_overall["Feature"].isin(["Age", "Sex", "AvgDriveKM"])]
    top_n      = min(20, len(brain_only))
    top_feats  = brain_only.head(top_n).copy()


    # Truncate long feature names for display
    top_feats["Label"] = top_feats["Feature"].str.slice(0, 45)

    age_order  = ['30-40', '40-50', '50-60', '60-70']
    bar_colors = [
        '#C73E1D' if d > 0 else '#2E86AB'
        for d in top_feats["SHAP_MeanDir_mean"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 6))

    # Panel (a): SHAP importance bar chart
    ax = axes[0]
    y_pos = np.arange(top_n)
    ax.barh(y_pos, top_feats["SHAP_MeanAbs_mean"], color=bar_colors, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_feats["Label"], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(
        "a  SHAP Feature Importance\n"
        "red = larger volume → higher crash risk\n"
        "blue = larger volume → lower crash risk",
        fontweight="bold", loc="left", fontsize=8
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): SHAP direction by age group (All.Tct combined)
    ax = axes[1]
    for i, feat in enumerate(top_feats["Feature"]):
        for ag in age_order:
            sub = shap_by_age[
                (shap_by_age["Feature"] == feat) & (shap_by_age["AgeGroup"] == ag)
            ]
            if len(sub) > 0:
                val = float(sub["SHAP_MeanDir_mean"].values[0])
                ax.scatter(val, i, color=AGE_COLORS[ag], s=18, alpha=0.85, zorder=3)

    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_yticks(np.arange(top_n))
    ax.set_yticklabels(top_feats["Label"], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean SHAP value  (positive = higher crash risk)")
    ax.set_title(
        "b  SHAP Direction by Age Group\n(All.Tct combined crash outcome)",
        fontweight="bold", loc="left", fontsize=8
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor=AGE_COLORS[ag], label=AGE_LABELS.get(ag, ag))
        for ag in age_order
    ]
    ax.legend(handles=legend_handles, title="Age group", fontsize=7,
              title_fontsize=7, loc="lower right")

    plt.tight_layout()

    out_png = os.path.join(fig_dir, f"FigureSHAP_summary_{current_dt}.png")
    out_pdf = os.path.join(fig_dir, f"FigureSHAP_summary_{current_dt}.pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  SHAP figure saved: {out_png}")


if RUN_SHAP and SAVE_FIGURES:
    print("\nGenerating SHAP summary figure...")
    plot_shap_summary()


# ============================================================
# 12b. ADDITIONAL MANUSCRIPT FIGURES
# ============================================================

def plot_calibration_figure():
    """
    Multi-panel reliability diagrams (calibration plots) for each of the four
    age groups, combined crash outcome (AccidentAll).

    Each panel shows:
      - diagonal reference (perfect calibration)
      - 95% bootstrap CI band (shaded)
      - observed event rate vs mean predicted probability (dots + line)
    """
    age4 = ['30-40', '40-50', '50-60', '60-70']
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
    for ax, ag in zip(axes, age4):
        rel_f = os.path.join(
            calib_dir, f"calibration_reliability_{ag}_AccidentAll_{current_dt}.csv"
        )
        if not os.path.isfile(rel_f):
            ax.set_visible(False)
            continue
        rel = pd.read_csv(rel_f).dropna(subset=["pred", "obs"])
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.7, label="Perfect")
        if "obs_lo" in rel.columns and "obs_hi" in rel.columns:
            ax.fill_between(
                rel["pred"], rel["obs_lo"], rel["obs_hi"],
                alpha=0.25, color=AGE_COLORS.get(ag, "steelblue")
            )
        ax.plot(
            rel["pred"], rel["obs"], "o-",
            color=AGE_COLORS.get(ag, "steelblue"),
            markersize=4, linewidth=1.2, label="Model"
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability", fontsize=7)
        ax.set_title(f"{AGE_LABELS.get(ag, ag)} years", fontsize=8, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Observed event rate", fontsize=7)
    plt.suptitle(
        "Calibration — Combined Crash Outcome (All.Tct)",
        fontsize=8, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    out = os.path.join(fig_dir, f"Figure_Calibration_{current_dt}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  Calibration figure saved: {out}")


def plot_dca_figure():
    """
    Multi-panel Decision Curve Analysis for each of the four age groups,
    combined crash outcome (AccidentAll).

    Each panel overlays:
      - model net benefit curve
      - 'treat all' net benefit curve (grey dashed)
      - net benefit = 0 reference (treat none)
    """
    age4 = ['30-40', '40-50', '50-60', '60-70']
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True, sharex=True)
    for ax, ag in zip(axes, age4):
        dca_f = os.path.join(dca_dir, f"dca_curve_{ag}_AccidentAll_{current_dt}.csv")
        if not os.path.isfile(dca_f):
            ax.set_visible(False)
            continue
        dca_sub = pd.read_csv(dca_f)
        t = dca_sub["threshold"]
        ax.plot(
            t, dca_sub["NB_model"],
            color=AGE_COLORS.get(ag, "steelblue"), linewidth=1.2, label="Model"
        )
        ax.plot(t, dca_sub["NB_all"], color="gray", linewidth=0.8,
                linestyle="--", label="Treat all")
        ax.axhline(0, color="black", linewidth=0.5, label="Treat none")
        ax.set_xlabel("Threshold probability", fontsize=7)
        ax.set_title(f"{AGE_LABELS.get(ag, ag)} years", fontsize=8, fontweight="bold")
        ax.set_xlim(0, 0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Net benefit", fontsize=7)
    legend_h = [
        mpatches.Patch(color="steelblue", label="Model"),
        mpatches.Patch(color="gray",      label="Treat all"),
        mpatches.Patch(color="black",     label="Treat none"),
    ]
    axes[-1].legend(handles=legend_h, fontsize=6, loc="upper right")
    plt.suptitle(
        "Decision Curve Analysis — Combined Crash Outcome (All.Tct)",
        fontsize=8, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    out = os.path.join(fig_dir, f"Figure_DCA_{current_dt}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  DCA figure saved: {out}")


def plot_roc_pr_figure():
    """
    Two-row × four-column figure:
      Row 1 — ROC curves (FPR vs TPR) per age group (AccidentAll)
      Row 2 — Precision-Recall curves per age group (AccidentAll)

    Uses pooled test predictions across all bootstrap iterations (same pool
    used for calibration and DCA).
    """
    if not os.path.isfile(preds_file):
        print("  [WARN] Predictions file missing; ROC/PR figure skipped.")
        return

    age4    = ['30-40', '40-50', '50-60', '60-70']
    preds_rp = pd.read_csv(preds_file)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))

    for col_i, ag in enumerate(age4):
        df_sub = preds_rp[
            (preds_rp["AgeGroup"] == ag) & (preds_rp["Accident"] == "AccidentAll")
        ]
        if len(df_sub) == 0 or len(np.unique(df_sub["y_true"])) < 2:
            axes[0, col_i].set_visible(False)
            axes[1, col_i].set_visible(False)
            continue

        y_rp = df_sub["y_true"].values.astype(int)
        p_rp = df_sub["p_hat"].values.astype(float)
        col  = AGE_COLORS.get(ag, "steelblue")
        lbl  = AGE_LABELS.get(ag, ag)

        # --- ROC ---
        fpr_v, tpr_v, _ = roc_curve(y_rp, p_rp)
        roc_val = roc_auc_score(y_rp, p_rp)
        ax = axes[0, col_i]
        ax.plot(fpr_v, tpr_v, color=col, linewidth=1.2)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.5)
        ax.set_title(f"{lbl} yrs\nAUC = {roc_val:.3f}", fontsize=7, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("True positive rate", fontsize=7)
        ax.set_xlabel("False positive rate", fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # --- PR ---
        prec_v, rec_v, _ = precision_recall_curve(y_rp, p_rp)
        pr_val   = auc(rec_v, prec_v)
        baseline = float(y_rp.mean())
        ax = axes[1, col_i]
        ax.plot(rec_v, prec_v, color=col, linewidth=1.2)
        ax.axhline(baseline, color="k", linewidth=0.5, linestyle="--",
                   label=f"Baseline = {baseline:.3f}")
        ax.set_title(f"PR-AUC = {pr_val:.3f}", fontsize=7)
        if col_i == 0:
            ax.set_ylabel("Precision", fontsize=7)
        ax.set_xlabel("Recall", fontsize=7)
        ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "ROC (top) and Precision-Recall (bottom) Curves — Combined Crash Outcome (All.Tct)",
        fontsize=8, fontweight="bold"
    )
    plt.tight_layout()
    out = os.path.join(fig_dir, f"Figure_ROC_PR_{current_dt}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  ROC/PR figure saved: {out}")


def plot_performance_heatmap():
    """
    Two-panel heatmap figure (age group × crash type):
      Panel (a): mean Test_ROC_AUC across bootstrap iterations
      Panel (b): mean Test_F1 across bootstrap iterations

    All cells including the pooled 30-69 group are shown.
    """
    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; performance heatmap skipped.")
        return

    metrics_h  = pd.read_csv(metrics_file)
    age_order_h   = ['30-40', '40-50', '50-60', '60-70', '30-70']
    crash_order_h = ['Accident01', 'Accident02', 'Accident03',
                     'Accident04', 'Accident05', 'Accident06', 'AccidentAll']
    xlabels = [CRASH_LABELS_SHORT.get(c, c) for c in crash_order_h]
    ylabels = [AGE_LABELS.get(a, a) for a in age_order_h]
    nr, nc  = len(age_order_h), len(crash_order_h)

    roc_mat = np.full((nr, nc), np.nan)
    f1_mat  = np.full((nr, nc), np.nan)
    for r_i, ag in enumerate(age_order_h):
        for c_i, acc in enumerate(crash_order_h):
            sub = metrics_h[(metrics_h["AgeGroup"] == ag) & (metrics_h["Accident"] == acc)]
            if len(sub) > 0:
                roc_mat[r_i, c_i] = sub["Test_ROC_AUC"].mean()
                f1_mat[r_i, c_i]  = sub["Test_F1"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, mat, title in zip(
        axes,
        [roc_mat, f1_mat],
        ["(a)  ROC-AUC", "(b)  F1-Score"]
    ):
        im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(nc))
        ax.set_xticklabels(xlabels, fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(nr))
        ax.set_yticklabels(ylabels, fontsize=7)
        ax.set_title(title, fontsize=8, fontweight="bold")
        for r_i in range(nr):
            for c_i in range(nc):
                v = mat[r_i, c_i]
                if not np.isnan(v):
                    txt_col = "white" if (v < 0.55 or v > 0.92) else "black"
                    ax.text(c_i, r_i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color=txt_col)
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle(
        "Model Performance by Age Group and Crash Type (mean across bootstrap iterations)",
        fontsize=8, fontweight="bold"
    )
    plt.tight_layout()
    out = os.path.join(fig_dir, f"Figure_Performance_Heatmap_{current_dt}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  Performance heatmap saved: {out}")


if SAVE_FIGURES:
    print("\nGenerating additional manuscript figures...")
    plot_calibration_figure()
    plot_dca_figure()
    plot_roc_pr_figure()
    plot_performance_heatmap()


# ============================================================
# 12c. BEST MODEL PER CELL
# ============================================================

def export_best_models():
    """
    Identify the best-performing bootstrap model per (age group × crash type) cell
    and copy it to models/best/ with a clean, cell-specific filename.

    Best model = highest Test_ROC_AUC across bootstrap iterations.

    Outputs
    -------
    models/best/best_{agegrp}_{accident}.pkl  — one file per cell
    models/best/best_model_registry.csv/.xlsx — lookup table with performance
        metrics and source bootstrap for each cell

    Usage (generalization study)
    ----------------------------
        import joblib
        artifact = joblib.load("models/best/best_30-40_AccidentAll.pkl")
        model      = artifact['model']       # fitted RandomForestClassifier
        imputer    = artifact['imputer']     # SimpleImputer (median)
        feat_names = artifact['feature_names']  # ordered list of selected features
        # Apply to new data:
        X_new_imp  = imputer.transform(X_new[:, mask])  # where mask = artifact['rfecv_support']
        y_proba    = model.predict_proba(X_new_imp)[:, 1]
    """
    print("\nExporting best models per cell...")
    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; best model export skipped.")
        return

    best_dir = os.path.join(models_dir, "best")
    os.makedirs(best_dir, exist_ok=True)

    metrics_bm   = pd.read_csv(metrics_file)
    registry_rows = []

    for (ag, acc), grp in metrics_bm.groupby(["AgeGroup", "Accident"]):
        ag, acc = str(ag), str(acc)
        valid = grp.dropna(subset=["Test_ROC_AUC"])
        if len(valid) == 0:
            continue
        best_row  = valid.loc[valid["Test_ROC_AUC"].idxmax()]
        best_boot = int(best_row["Bootstrap"])

        src_filename = f"model_{ag}_{acc}_boot{best_boot:02d}.pkl"
        src_path     = os.path.join(models_dir, src_filename)
        dst_path     = os.path.join(best_dir, f"best_{ag}_{acc}.pkl")

        if os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)
            status = "ok"
        else:
            status = "source_missing"

        pr_auc_val = (
            round(float(best_row["Test_PR_AUC"]), 4)
            if "Test_PR_AUC" in best_row.index and not pd.isna(best_row["Test_PR_AUC"])
            else np.nan
        )
        registry_rows.append({
            "AgeGroup":         ag,
            "Age Group":        AGE_LABELS.get(ag, ag),
            "Accident":         acc,
            "Crash Type":       CRASH_LABELS_SHORT.get(acc, acc),
            "Best_Bootstrap":   best_boot,
            "Test_ROC_AUC":     round(float(best_row["Test_ROC_AUC"]), 4),
            "Test_F1":          round(float(best_row["Test_F1"]), 4)
                                if not pd.isna(best_row["Test_F1"]) else np.nan,
            "Test_PR_AUC":      pr_auc_val,
            "Model_file":       f"best_{ag}_{acc}.pkl",
            "Status":           status,
        })

    if registry_rows:
        reg_df   = pd.DataFrame(registry_rows)
        reg_csv  = os.path.join(best_dir, "best_model_registry.csv")
        reg_xlsx = os.path.join(best_dir, "best_model_registry.xlsx")
        reg_df.to_csv(reg_csv,   index=False)
        reg_df.to_excel(reg_xlsx, index=False)
        n_ok = sum(1 for r in registry_rows if r["Status"] == "ok")
        print(f"  Best models directory: {best_dir}")
        print(f"  Registry: {reg_csv}")
        print(f"  {n_ok}/{len(registry_rows)} models copied successfully.")
    else:
        print("  [WARN] No best models identified (metrics file may be empty).")


export_best_models()


# ============================================================
# 13. STATISTICAL TESTS — Mann-Whitney U + Benjamini-Hochberg FDR
# ============================================================

def run_statistical_tests():
    """
    Pairwise Mann-Whitney U tests for age-group comparisons of ROC-AUC and F1-Score
    on the combined crash outcome (AccidentAll).

    Uses the 20 per-bootstrap test scores as the sample for each age group.
    Applies Benjamini-Hochberg FDR correction across all 12 comparisons
    (6 age-group pairs × 2 metrics).

    Outputs
    -------
    StatTests_pairwise_age.csv / .xlsx  in the tables directory.
    """
    print("\nRunning statistical tests (Mann-Whitney U + FDR)...")
    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; statistical tests skipped.")
        return

    metrics_st = pd.read_csv(metrics_file)
    age4       = ['30-40', '40-50', '50-60', '60-70']
    rows       = []

    for i, ag1 in enumerate(age4):
        for ag2 in age4[i + 1:]:
            for col, lbl in [("Test_ROC_AUC", "ROC-AUC"), ("Test_F1", "F1-Score")]:
                a = metrics_st[
                    (metrics_st["AgeGroup"] == ag1) & (metrics_st["Accident"] == "AccidentAll")
                ][col].dropna().values
                b = metrics_st[
                    (metrics_st["AgeGroup"] == ag2) & (metrics_st["Accident"] == "AccidentAll")
                ][col].dropna().values

                if len(a) < 3 or len(b) < 3:
                    u_stat, p_raw = np.nan, np.nan
                else:
                    u_stat, p_raw = stats.mannwhitneyu(a, b, alternative='two-sided')
                    u_stat, p_raw = float(u_stat), float(p_raw)

                d = cohen_d(a, b)
                rows.append({
                    "Comparison":    f"{AGE_LABELS.get(ag1, ag1)} vs {AGE_LABELS.get(ag2, ag2)}",
                    "Metric":        lbl,
                    "Mean_1":        round(float(np.mean(a)), 4) if len(a) > 0 else np.nan,
                    "SD_1":          round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else np.nan,
                    "n_1":           len(a),
                    "Mean_2":        round(float(np.mean(b)), 4) if len(b) > 0 else np.nan,
                    "SD_2":          round(float(np.std(b, ddof=1)), 4) if len(b) > 1 else np.nan,
                    "n_2":           len(b),
                    "U_statistic":   round(u_stat, 2) if not np.isnan(u_stat) else np.nan,
                    "p_raw":         round(p_raw, 4)  if not np.isnan(p_raw)  else np.nan,
                    "Cohen_d":       round(d, 3)       if not np.isnan(d)      else np.nan,
                })

    df_st = pd.DataFrame(rows)

    # Benjamini-Hochberg FDR correction over all non-NaN p-values
    p_vals = df_st["p_raw"].values.astype(float)
    valid  = ~np.isnan(p_vals)
    p_fdr  = np.full(len(p_vals), np.nan)
    if valid.sum() > 0:
        # BH correction: sort → adjust → enforce monotonicity → unsort
        idx_valid  = np.where(valid)[0]
        ps         = p_vals[valid]
        n_tests    = len(ps)
        order      = np.argsort(ps)
        sorted_p   = ps[order]
        # Adjusted p on sorted array: p_sorted[i] * n / (i+1)
        sorted_adj = sorted_p * n_tests / (np.arange(1, n_tests + 1))
        # Enforce monotonicity from bottom up (cummin from highest rank)
        sorted_adj = np.minimum.accumulate(sorted_adj[::-1])[::-1]
        sorted_adj = np.minimum(sorted_adj, 1.0)
        # Unsort back to original order
        p_adj      = np.empty_like(sorted_adj)
        p_adj[order] = sorted_adj
        p_fdr[idx_valid] = p_adj

    df_st["p_FDR"] = [round(float(v), 4) if not np.isnan(v) else np.nan for v in p_fdr]
    df_st["sig_FDR_0.05"] = df_st["p_FDR"].apply(
        lambda v: "yes" if (not np.isnan(v) and v < 0.05) else "no"
    )

    out_stem = os.path.join(tab_dir, "StatTests_pairwise_age")
    df_st.to_csv(  out_stem + ".csv",  index=False)
    df_st.to_excel(out_stem + ".xlsx", index=False)
    print(f"  Statistical tests saved: {out_stem}.csv")
    sig_count = (df_st["sig_FDR_0.05"] == "yes").sum()
    print(f"  Significant after FDR: {sig_count} / {len(df_st)} comparisons")


run_statistical_tests()


# ============================================================
# 14. PERMUTATION TEST (lightweight — no RFECV)
# ============================================================

def run_permutation_tests(n_permutations: int = 200):
    """
    Empirical permutation test for each age-group × crash-type cell.

    Procedure
    ---------
    For each cell:
      1. Observed mean ROC-AUC is read from the already-computed metrics CSV.
      2. n_permutations times: shuffle y labels, do a single 70/30 stratified split,
         impute, apply SMOTE (k=5 or adaptive), train a Random Forest with a fixed
         representative configuration, record test ROC-AUC.
      3. p-value = proportion of permuted ROC-AUC >= observed mean ROC-AUC.

    RFECV is deliberately skipped to keep computation feasible.
    The RF configuration used is n_estimators=200, class_weight='balanced', which
    is a typical best-param choice from the real runs.

    Outputs
    -------
    PermutationTest_results.csv / .xlsx  in the tables directory.
    """
    print(f"\nRunning permutation tests ({n_permutations} permutations per cell)...")
    if not os.path.isfile(metrics_file):
        print("  [WARN] Metrics file missing; permutation tests skipped.")
        return

    metrics_pt = pd.read_csv(metrics_file)
    perm_rows  = []
    perm_rng   = np.random.default_rng(42)   # reproducible permutation seed

    # Fixed RF config — representative of typical GridSearchCV best params
    rf_perm = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        min_samples_split=2, min_samples_leaf=1,
        class_weight='balanced', random_state=0,
    )

    cells = (
        metrics_pt[["AgeGroup", "Accident"]]
        .drop_duplicates()
        .sort_values(["AgeGroup", "Accident"])
        .values.tolist()
    )
    total_cells = len(cells)

    for cell_idx, (agegrp, accident_type) in enumerate(cells, start=1):
        min_age, max_age = map(int, agegrp.split('-'))
        age_filt  = datas[(datas['Age'] >= min_age) & (datas['Age'] < max_age)].copy()
        acc_cols  = [c for c in datas.columns if c.startswith('Accident')]

        feat_cols = [c for c in age_filt.columns if c not in acc_cols and c != "SubjectID"]
        if accident_type not in age_filt.columns:
            continue

        X_all = age_filt[feat_cols].to_numpy(dtype=float)
        y_all = age_filt[accident_type].to_numpy(dtype=int)

        if len(np.unique(y_all)) < 2 or np.min(np.bincount(y_all)) < 3:
            perm_rows.append({
                "AgeGroup": agegrp, "Accident": accident_type,
                "Observed_ROC_AUC": np.nan, "Perm_Mean_ROC_AUC": np.nan,
                "p_value": np.nan, "n_permutations": n_permutations,
                "note": "skipped: insufficient class balance",
            })
            continue

        # Observed mean ROC-AUC from real runs
        sub_obs = metrics_pt[
            (metrics_pt["AgeGroup"] == agegrp) & (metrics_pt["Accident"] == accident_type)
        ]
        obs_roc = float(sub_obs["Test_ROC_AUC"].mean()) if len(sub_obs) > 0 else np.nan

        perm_rocs = []
        for perm_i in range(n_permutations):
            y_perm = perm_rng.permutation(y_all)

            if np.min(np.bincount(y_perm.astype(int))) < 2:
                continue

            try:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X_all, y_perm, test_size=0.30, stratify=y_perm,
                    random_state=int(perm_rng.integers(0, 2**31))
                )
                imp = SimpleImputer(strategy='median').fit(X_tr)
                X_tr = imp.transform(X_tr)
                X_te = imp.transform(X_te)

                minority = int(np.min(np.bincount(y_tr.astype(int))))
                k_sm     = min(5, minority - 1)
                if k_sm < 1:
                    continue
                sm_p = SMOTE(random_state=int(perm_rng.integers(0, 2**31)), k_neighbors=k_sm)
                X_tr_r, y_tr_r = sm_p.fit_resample(X_tr, y_tr)

                rf_perm.fit(X_tr_r, y_tr_r)
                if len(np.unique(y_te)) < 2:
                    continue
                p_te     = rf_perm.predict_proba(X_te)[:, 1]
                perm_rocs.append(float(roc_auc_score(y_te, p_te)))
            except Exception:
                continue

        if len(perm_rocs) == 0:
            p_val = np.nan
        else:
            p_val = float(np.mean(np.array(perm_rocs) >= obs_roc)) if not np.isnan(obs_roc) else np.nan

        perm_rows.append({
            "AgeGroup":            agegrp,
            "Age Group (display)": AGE_LABELS.get(agegrp, agegrp),
            "Accident":            accident_type,
            "Crash Type":          CRASH_LABELS_SHORT.get(accident_type, accident_type),
            "Observed_ROC_AUC":    round(obs_roc, 4) if not np.isnan(obs_roc) else np.nan,
            "Perm_Mean_ROC_AUC":   round(float(np.mean(perm_rocs)), 4) if perm_rocs else np.nan,
            "Perm_SD_ROC_AUC":     round(float(np.std(perm_rocs)), 4)  if perm_rocs else np.nan,
            "n_valid_perms":       len(perm_rocs),
            "n_permutations":      n_permutations,
            "p_value":             round(p_val, 4) if not np.isnan(p_val) else np.nan,
        })
        print(f"  [{cell_idx}/{total_cells}] {agegrp} | {accident_type} | "
              f"obs={obs_roc:.3f} | p={p_val:.3f} ({len(perm_rocs)} valid perms)")

    df_perm = pd.DataFrame(perm_rows)
    out_stem = os.path.join(tab_dir, "PermutationTest_results")
    df_perm.to_csv(  out_stem + ".csv",  index=False)
    df_perm.to_excel(out_stem + ".xlsx", index=False)
    print(f"  Permutation test results saved: {out_stem}.csv")


run_permutation_tests(n_permutations=200)


# ============================================================
# 15. FEATURE STABILITY (JACCARD SIMILARITY ACROSS BOOTSTRAPS)
# ============================================================

def run_feature_stability():
    """
    Quantify how reproducibly RFECV selects features across bootstrap iterations.

    For each age-group × crash-type cell, compute the pairwise Jaccard similarity
    between every pair of bootstrap feature sets, then report:
      - mean Jaccard (higher = more stable selection)
      - SD Jaccard
      - median Jaccard
      - min Jaccard

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Outputs
    -------
    FeatureStability_Jaccard.csv / .xlsx  in the tables directory.
    Also exports a summary heatmap (age × crash type) as a PNG figure.
    """
    print("\nComputing feature stability (Jaccard similarity)...")
    sel_combined = os.path.join(sel_dir, "combined_rfecv_selection.csv")
    if not os.path.isfile(sel_combined):
        print("  [WARN] combined_rfecv_selection.csv not found; stability analysis skipped.")
        return

    sel_df = pd.read_csv(sel_combined)
    rows   = []

    for (agegrp, accident), grp in sel_df.groupby(["MinAge", "MaxAge", "Accident"],
                                                    sort=True, as_index=False).__iter__(
    ) if False else sel_df.assign(
        agegrp=sel_df["MinAge"].astype(str) + "-" + sel_df["MaxAge"].astype(str)
    ).groupby(["agegrp", "Accident"]):

        sets = [set(json.loads(r["Selected_Features"])) for _, r in grp.iterrows()]
        n    = len(sets)
        if n < 2:
            continue

        jaccards = []
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(sets[i] & sets[j])
                union = len(sets[i] | sets[j])
                jaccards.append(inter / union if union > 0 else 0.0)

        mean_size = float(np.mean([len(s) for s in sets]))
        rows.append({
            "AgeGroup":        agegrp,
            "Age Group":       AGE_LABELS.get(agegrp, agegrp),
            "Accident":        accident,
            "Crash Type":      CRASH_LABELS_SHORT.get(accident, accident),
            "n_bootstraps":    n,
            "Mean_n_features": round(mean_size, 1),
            "Jaccard_mean":    round(float(np.mean(jaccards)), 4),
            "Jaccard_sd":      round(float(np.std(jaccards)), 4),
            "Jaccard_median":  round(float(np.median(jaccards)), 4),
            "Jaccard_min":     round(float(np.min(jaccards)), 4),
            "n_pairs":         len(jaccards),
        })

    if not rows:
        print("  [WARN] No stability data produced.")
        return

    df_stab = pd.DataFrame(rows).sort_values(["AgeGroup", "Accident"])
    out_stem = os.path.join(tab_dir, "FeatureStability_Jaccard")
    df_stab.to_csv(  out_stem + ".csv",  index=False)
    df_stab.to_excel(out_stem + ".xlsx", index=False)
    print(f"  Feature stability saved: {out_stem}.csv")

    # Heatmap of mean Jaccard (age groups × crash types)
    age_order_h  = ['30-40', '40-50', '50-60', '60-70', '30-70']
    crash_order_h = ['Accident01', 'Accident02', 'Accident03', 'Accident04',
                     'Accident05', 'Accident06', 'AccidentAll']
    matrix = np.full((len(age_order_h), len(crash_order_h)), np.nan)
    for r_i, ag in enumerate(age_order_h):
        for c_i, acc in enumerate(crash_order_h):
            sub = df_stab[(df_stab["AgeGroup"] == ag) & (df_stab["Accident"] == acc)]
            if len(sub) > 0:
                matrix[r_i, c_i] = sub["Jaccard_mean"].values[0]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(crash_order_h)))
    ax.set_xticklabels([CRASH_LABELS_SHORT.get(c, c) for c in crash_order_h], fontsize=7)
    ax.set_yticks(range(len(age_order_h)))
    ax.set_yticklabels([AGE_LABELS.get(a, a) for a in age_order_h], fontsize=7)
    ax.set_title("Feature Stability: Mean Jaccard Similarity across Bootstrap Iterations",
                 fontsize=8, fontweight="bold")
    for r_i in range(len(age_order_h)):
        for c_i in range(len(crash_order_h)):
            val = matrix[r_i, c_i]
            if not np.isnan(val):
                ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color="black" if val < 0.7 else "white")
    plt.colorbar(im, ax=ax, label="Jaccard similarity", shrink=0.8)
    plt.tight_layout()
    hmap_path = os.path.join(fig_dir, f"FeatureStability_Jaccard_heatmap_{current_dt}.png")
    fig.savefig(hmap_path, dpi=300)
    plt.close(fig)
    print(f"  Jaccard heatmap saved: {hmap_path}")


run_feature_stability()


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 70)
print("Pipeline complete.")
print(f"  Completed runs : {n_completed}")
print(f"  Skipped runs   : {n_skipped}")
print(f"  Output         : {base_output_dir}")
print("=" * 70)
