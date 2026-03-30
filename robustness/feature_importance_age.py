"""
08_feature_importance_across_age.py
Analyse how feature importance (SHAP) varies across age groups.
Computes Jaccard overlap of top-N SHAP features between all age-group pairs.

Input:  Combined SHAP overall summary CSV
Output: scripts/output/shap_jaccard_across_age.csv
        scripts/output/shap_top15_overlap_heatmap.png
        scripts/output/shap_rank_correlation_across_age.csv
"""
import pandas as pd
import numpy as np
import os
from itertools import combinations
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, '..')  # repo root

# SHAP data from summary_tables/ (public repo canonical path)
SHAP_COMBINED = os.path.join(
    BASE_DIR, 'output', 'summary_tables', 'Combined_SHAP_Overall.csv'
)
# Optional: age-specific SHAP file if present (not required for public repo)
SHAP_BY_AGE_CSV = os.path.join(
    BASE_DIR, 'output', 'summary_tables', 'Combined_SHAP_ByAge.csv'
)

OUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

AGE_MAP = {"30-40": "30-39", "40-50": "40-49", "50-60": "50-59", "60-70": "60-69"}
AGE_LABELS = ["30-39", '40-49', '50-59', '60-69']
# Exclude demographic features for brain-region-only analysis
DEMO_FEATURES = ['Age', 'Sex', 'AvgDriveKM']


def load_shap_data():
    """Load SHAP data, try age-specific first, then combined."""
    if os.path.exists(SHAP_BY_AGE_CSV):
        print(f"Loading age-specific SHAP: {SHAP_BY_AGE_CSV}")
        df = pd.read_csv(SHAP_BY_AGE_CSV, encoding='utf-8-sig')
        df.rename(columns={
            'AgeGroup': 'AgeLabel',
            'SHAP_MeanAbs_mean': 'SHAP_MeanAbs',
            'SHAP_MeanDir_mean': 'SHAP_MeanDir',
        }, inplace=True)
        df['AgeLabel'] = df['AgeLabel'].astype(str).map(
            lambda x: AGE_MAP.get(x, x)
        )
        return df, 'age_specific'
    elif os.path.exists(SHAP_COMBINED):
        print(f"Loading combined SHAP (no age breakdown): {SHAP_COMBINED}")
        df = pd.read_csv(SHAP_COMBINED, encoding='utf-8-sig')
        df.rename(columns={
            'SHAP_MeanAbs_mean': 'SHAP_MeanAbs',
            'SHAP_MeanDir_mean': 'SHAP_MeanDir',
        }, inplace=True)
        return df, 'combined'
    else:
        raise FileNotFoundError(
            f"No SHAP data found."
        )



def jaccard(set_a, set_b):
    """Jaccard similarity between two sets."""
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def compute_jaccard_across_ages(shap_df, top_n=15):
    """Compute Jaccard overlap of top-N SHAP features between age groups."""
    rows = []

    for age_label in AGE_LABELS:
        # Filter to this age group and crash type
        mask = (shap_df['AgeLabel'] == age_label)

        sub = shap_df[mask].copy()
        if sub.empty:
            print(f"  WARNING: No data for {age_label} {crash_type}")
            continue

        # Exclude demographics
        sub = sub[~sub['Feature'].isin(DEMO_FEATURES)]
        sub = sub.sort_values('SHAP_MeanAbs', ascending=False)
        top_features = set(sub.head(top_n)['Feature'].tolist())
        rows.append({'age': age_label, 'top_features': top_features})

    # Pairwise Jaccard
    jaccard_rows = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        j_val = jaccard(a['top_features'], b['top_features'])
        overlap = a['top_features'] & b['top_features']
        jaccard_rows.append({
            'Age Group 1': a['age'],
            'Age Group 2': b['age'],
            f'Jaccard (top {top_n})': f"{j_val:.3f}",
            'Shared features': len(overlap),
            'Overlap': ', '.join(sorted(overlap)) if overlap else 'None',
        })

    return pd.DataFrame(jaccard_rows), rows


def compute_rank_correlation(shap_df):
    """Compute Spearman rank correlation of SHAP values between age groups."""
    from scipy.stats import spearmanr

    age_ranks = {}
    for age_label in AGE_LABELS:
        mask = (shap_df['AgeLabel'] == age_label)

        sub = shap_df[mask].copy()
        sub = sub[~sub['Feature'].isin(DEMO_FEATURES)]
        sub = sub.sort_values('SHAP_MeanAbs', ascending=False).reset_index(drop=True)
        age_ranks[age_label] = sub.set_index('Feature')['SHAP_MeanAbs']

    # Pairwise Spearman
    rows = []
    for a1, a2 in combinations(AGE_LABELS, 2):
        common = age_ranks[a1].index.intersection(age_ranks[a2].index)
        if len(common) < 5:
            continue
        rho, pval = spearmanr(
            age_ranks[a1].loc[common].values,
            age_ranks[a2].loc[common].values
        )
        rows.append({
            'Age Group 1': a1,
            'Age Group 2': a2,
            'Spearman rho': f"{rho:.3f}",
            'P-value': f"{pval:.4f}" if pval >= 0.001 else "< 0.001",
            'N features': len(common),
        })

    return pd.DataFrame(rows)


def plot_jaccard_heatmap(jaccard_df, top_n=15):
    """Plot heatmap of Jaccard similarity across age groups."""
    mat = np.ones((len(AGE_LABELS), len(AGE_LABELS)))
    for _, row in jaccard_df.iterrows():
        i = AGE_LABELS.index(row['Age Group 1'])
        j = AGE_LABELS.index(row['Age Group 2'])
        val = float(row[f'Jaccard (top {top_n})'])
        mat[i, j] = val
        mat[j, i] = val

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(len(AGE_LABELS)))
    ax.set_yticks(range(len(AGE_LABELS)))
    ax.set_xticklabels(AGE_LABELS)
    ax.set_yticklabels(AGE_LABELS)

    for i in range(len(AGE_LABELS)):
        for j in range(len(AGE_LABELS)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha='center', va='center',
                    color='white' if mat[i, j] > 0.5 else 'black', fontsize=12)

    ax.set_title(f'Jaccard Overlap of Top-{top_n} SHAP Features\nAcross Age Groups (All.Tct)')
    plt.colorbar(im, ax=ax, label='Jaccard Similarity')
    plt.tight_layout()

    figpath = os.path.join(OUT_DIR, f'shap_top{top_n}_overlap_heatmap.png')
    plt.savefig(figpath, dpi=300)
    print(f"Saved: {figpath}")
    plt.close()


def main():
    shap_df, source_type = load_shap_data()
    print(f"Source type: {source_type}")
    print(f"Columns: {list(shap_df.columns)}")
    print(f"Shape: {shap_df.shape}")

    if source_type == 'combined':
        print("WARNING: Only combined SHAP (no age breakdown). Exiting.")
        return

    # Jaccard overlap for top-15 and top-10
    for top_n in [10, 15]:
        jac_df, _ = compute_jaccard_across_ages(shap_df, top_n=top_n)
        outpath = os.path.join(OUT_DIR, f'shap_jaccard_top{top_n}_across_age.csv')
        jac_df.to_csv(outpath, index=False, encoding='utf-8-sig')
        print(f"\nSaved: {outpath}")
        print(jac_df.to_string(index=False))

    # Plot heatmap for top-15
    plot_jaccard_heatmap(jac_df, top_n=15)

    # Rank correlation
    rank_df = compute_rank_correlation(shap_df)
    outpath = os.path.join(OUT_DIR, 'shap_rank_correlation_across_age.csv')
    rank_df.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {outpath}")
    print(rank_df.to_string(index=False))


if __name__ == '__main__':
    main()
