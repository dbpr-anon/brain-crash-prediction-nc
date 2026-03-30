"""
plot_sensitivity_figure.py
--------------------------
Generates Supplementary Figure 6: Sensitivity Analysis Visualization.

Two-panel figure:
  (a) Grouped bar chart: incremental ROC-AUC across four logistic regression
      models (Demo only, +TotalGM, +100 Regions) plus the full RF pipeline,
      by age group. Shows the step-wise contribution of regional vs. global GM.
  (b) Horizontal bar chart: the 9 brain regions that retain a consistently
      negative partial Spearman correlation with crash risk across all four
      age groups after controlling for demographics and TotalGM. Bars show
      mean |partial r| across age groups; colours indicate anatomical lobe.

Usage:
    python data/plot_sensitivity_figure.py \
        --sensitivity output/sensitivity \
        --out output/figures

Outputs:
    FigureSF6_SensitivityAnalysis.png
    FigureSF6_SensitivityAnalysis.pdf

Dependencies: pandas, matplotlib, numpy (standard; no nilearn required).
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Hardcoded Full RF ROC-AUC values (from Table 2 of main manuscript)
# ---------------------------------------------------------------------------
RF_ROC = {
    "30–39": 0.869,
    "40–49": 0.870,
    "50–59": 0.875,
    "60–69": 0.846,
}

# ---------------------------------------------------------------------------
# Anatomical lobe classification for the 9 consistently protective regions
# ---------------------------------------------------------------------------
LOBE_COLOURS = {
    "Parietal":  "#2166ac",   # blue
    "Occipital": "#4dac26",   # green
    "Frontal":   "#d6604d",   # red-orange
}

REGION_LOBE = {
    "Left superior parietal lobule":  "Parietal",
    "Left supramarginal gyrus":       "Parietal",
    "Right angular gyrus":            "Parietal",
    "Left precuneus":                 "Parietal",
    "Left calcarine cortex":          "Occipital",
    "Left cuneus":                    "Occipital",
    "Left occipital fusiform gyrus":  "Occipital",
    "Right occipital fusiform gyrus": "Occipital",
    "Right superior frontal gyrus":   "Frontal",
}


def load_incremental_roc(sensitivity_dir: str) -> pd.DataFrame:
    path = os.path.join(sensitivity_dir, "Sensitivity_IncrementalROC.csv")
    df = pd.read_csv(path)
    # Expected columns: AgeGroup, AgeLabel, Accident, CrashLabel,
    #   ModelA_ROC, ModelB_ROC, ModelC_ROC
    # Keep only All.Tct rows and the four age-stratified groups
    df = df[df["CrashLabel"] == "All.Tct"].copy()
    df = df[df["AgeLabel"].isin(RF_ROC.keys())].copy()
    df["AgeLabel"] = pd.Categorical(df["AgeLabel"],
                                     categories=list(RF_ROC.keys()),
                                     ordered=True)
    df = df.sort_values("AgeLabel")
    return df


def load_partial_corr(sensitivity_dir: str) -> pd.DataFrame:
    path = os.path.join(sensitivity_dir, "Sensitivity_PartialCorr_AllTct.csv")
    df = pd.read_csv(path)
    return df


def load_direction_consistency(sensitivity_dir: str) -> pd.DataFrame:
    path = os.path.join(sensitivity_dir, "Sensitivity_DirectionConsistency.csv")
    df = pd.read_csv(path)
    return df


def compute_consistent_regions(dc: pd.DataFrame, pc: pd.DataFrame) -> pd.DataFrame:
    """Return the 9 consistently protective regions with mean |partial r|."""
    consistent = dc[dc["Consistent_protective_partial"] == True]["Region"].tolist()

    # For each consistent region, compute mean |partial r| across age groups
    # (exclude the pooled 30-70 group)
    age_groups = ["30-40", "40-50", "50-60", "60-70"]
    rows = []
    for region in consistent:
        subset = pc[(pc["Region"] == region) &
                    (pc["AgeGroup"].isin(age_groups))]
        if len(subset) == 0:
            continue
        mean_abs_r = subset["Spearman_r_partial"].abs().mean()
        rows.append({"Region": region, "Mean_abs_partial_r": mean_abs_r})

    result = pd.DataFrame(rows).sort_values("Mean_abs_partial_r", ascending=True)
    return result


def panel_a(ax, roc_df: pd.DataFrame) -> None:
    """Grouped bar chart: incremental ROC-AUC by model and age group."""
    age_labels = list(RF_ROC.keys())
    n_ages = len(age_labels)
    x = np.arange(n_ages)
    bar_width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width

    colours = {
        "Demo only":    "#d1e5f0",
        "+TotalGM":     "#92c5de",
        "+100 Regions": "#2166ac",
        "Full RF":      "#b2182b",
    }

    # Demographics only
    vals_a = roc_df["ModelA_ROC"].values
    bars_a = ax.bar(x + offsets[0], vals_a, bar_width,
                    color=colours["Demo only"], edgecolor="white",
                    linewidth=0.6, label="Demo only")

    # +TotalGM
    vals_b = roc_df["ModelB_ROC"].values
    bars_b = ax.bar(x + offsets[1], vals_b, bar_width,
                    color=colours["+TotalGM"], edgecolor="white",
                    linewidth=0.6, label="+TotalGM")

    # +100 Regions
    vals_c = roc_df["ModelC_ROC"].values
    bars_c = ax.bar(x + offsets[2], vals_c, bar_width,
                    color=colours["+100 Regions"], edgecolor="white",
                    linewidth=0.6, label="+100 Regions")

    # Full RF
    vals_rf = np.array([RF_ROC[ag] for ag in age_labels])
    bars_rf = ax.bar(x + offsets[3], vals_rf, bar_width,
                     color=colours["Full RF"], edgecolor="white",
                     linewidth=0.6, label="Full RF")

    # Chance line
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8,
               label="Chance (0.50)")

    # Δ annotations: TotalGM over Demo
    for i, (va, vb) in enumerate(zip(vals_a, vals_b)):
        delta = vb - va
        sign = "+" if delta >= 0 else ""
        ax.annotate(f"{sign}{delta:.3f}",
                    xy=(x[i] + offsets[1], max(va, vb) + 0.005),
                    ha="center", va="bottom", fontsize=5.5, color="#4a4a4a",
                    rotation=90)

    # Δ annotations: 100Regions over TotalGM
    for i, (vb, vc) in enumerate(zip(vals_b, vals_c)):
        delta = vc - vb
        ax.annotate(f"+{delta:.3f}",
                    xy=(x[i] + offsets[2], vc + 0.005),
                    ha="center", va="bottom", fontsize=5.5, color="#1a4f82",
                    rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{ag} yrs" for ag in age_labels], fontsize=8)
    ax.set_ylabel("ROC-AUC", fontsize=9)
    ax.set_ylim(0.42, 0.99)
    ax.set_yticks(np.arange(0.5, 1.0, 0.1))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.18),
              frameon=False, ncol=5, columnspacing=0.6, handlelength=1.2)
    ax.set_title("(a) Incremental ROC-AUC: global vs. regional grey matter",
                 fontsize=9, loc="left", pad=6)


def panel_b(ax, region_df: pd.DataFrame) -> None:
    """Horizontal bar chart: 9 consistently protective regions."""
    regions = region_df["Region"].tolist()
    vals = region_df["Mean_abs_partial_r"].values

    # Shorten region names for axis
    short_names = []
    for r in regions:
        r = r.replace("Left ", "L. ").replace("Right ", "R. ")
        r = r.replace("occipital fusiform", "occ. fusiform")
        r = r.replace("superior parietal lobule", "sup. parietal lobule")
        r = r.replace("supramarginal", "supramarginal")
        r = r.replace("calcarine", "calcarine")
        r = r.replace("superior frontal", "sup. frontal")
        short_names.append(r)

    colours = [LOBE_COLOURS[REGION_LOBE.get(r, "Parietal")] for r in regions]
    y = np.arange(len(regions))

    bars = ax.barh(y, vals, color=colours, edgecolor="white",
                   linewidth=0.5, height=0.65)

    # Value labels
    for bar, v in zip(bars, vals):
        ax.text(v + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=6.5, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Mean |partial Spearman r|  (TotalGM controlled)", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend for lobes
    patches = [mpatches.Patch(color=c, label=lobe)
               for lobe, c in LOBE_COLOURS.items()]
    ax.legend(handles=patches, fontsize=7, loc="lower right", frameon=False)

    ax.set_title(
        "(b) Regions consistently protective after controlling for total GM\n"
        "     (9 of 100 retain negative direction in all four age groups)",
        fontsize=9, loc="left", pad=6)


def main(args):
    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    roc_df = load_incremental_roc(args.sensitivity)
    pc_df = load_partial_corr(args.sensitivity)
    dc_df = load_direction_consistency(args.sensitivity)

    # Verify column names
    # Normalise column names (script output uses _mean suffix)
    for old, new in [("ModelA_ROC_mean", "ModelA_ROC"),
                     ("ModelB_ROC_mean", "ModelB_ROC"),
                     ("ModelC_ROC_mean", "ModelC_ROC")]:
        if old in roc_df.columns:
            roc_df[new] = roc_df[old]

    required_roc = {"ModelA_ROC", "ModelB_ROC", "ModelC_ROC", "AgeLabel", "CrashLabel"}
    if not required_roc.issubset(set(roc_df.columns)):
        sys.exit(f"Missing columns in IncrementalROC CSV. Found: {list(roc_df.columns)}")

    region_df = compute_consistent_regions(dc_df, pc_df)
    if len(region_df) == 0:
        sys.exit("No consistently protective regions found. Check CSV files.")

    # ------------------------------------------------------------------
    # Build figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(wspace=0.42, left=0.06, right=0.97,
                        top=0.93, bottom=0.22)

    panel_a(axes[0], roc_df)
    panel_b(axes[1], region_df)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = os.path.join(args.out, f"FigureSF6_SensitivityAnalysis.{ext}")
        dpi = 300 if ext == "png" else None
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out_path}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot SF6: Sensitivity analysis figure")
    parser.add_argument(
        "--sensitivity",
        default="output/sensitivity",
        help="Path to sensitivity analysis output directory"
    )
    parser.add_argument(
        "--out",
        default="output/figures",
        help="Output directory for figures"
    )
    args = parser.parse_args()
    main(args)
