#!/usr/bin/env bash
# =============================================================================
# run_all.sh — code-availability-nc supplementary analysis runner
# =============================================================================
# Runs all four supplementary analyses in sequence:
#   1. Sex-stratified RF+RFECV+SHAP pipeline (Male)
#   2. Sex-stratified RF+RFECV+SHAP pipeline (Female)
#   3. Demographics-only baseline model
#   4. Global grey-matter sensitivity analysis
#
# Data file: expects neuro_crash_features.xlsx in the data/ folder at the
# repository root (i.e., data/neuro_crash_features.xlsx).
# Override with DATA=path/to/file.xlsx before running.
#
# Usage:
#   cd code-availability-nc
#   bash runners/run_all.sh
#
#   # Or with a custom data path:
#   DATA=/path/to/neuro_crash_features.xlsx bash run_all.sh
#
#   # To run only specific analyses:
#   bash run_all.sh sex_male sex_female
#   bash run_all.sh baseline sensitivity
#
# Each analysis writes outputs to its own subdirectory:
#   output/sex_male/started_YYYYMMDD_HHMM/rfecv-shap/
#   output/sex_female/started_YYYYMMDD_HHMM/rfecv-shap/
#   output_baseline/baseline_YYYYMMDD_HHMM/
#   output_sensitivity/sensitivity_YYYYMMDD_HHMM/
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# Data file: look in repo data/ folder
# ---------------------------------------------------------------------------
if [[ -n "${DATA:-}" ]]; then
    DATA_FILE="$DATA"
elif [[ -f "$REPO_ROOT/data/neuro_crash_features.xlsx" ]]; then
    DATA_FILE="$REPO_ROOT/data/neuro_crash_features.xlsx"
else
    echo "[ERROR] neuro_crash_features.xlsx not found."
    echo "  Place it at: $REPO_ROOT/data/neuro_crash_features.xlsx"
    echo "  Or set DATA=path/to/file.xlsx"
    exit 1
fi

echo "============================================================"
echo "  code-availability-nc — supplementary analysis runner"
echo "  Data: $DATA_FILE"
echo "  Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

# Which analyses to run (default: all four)
if [[ $# -eq 0 ]]; then
    ANALYSES=(sex_male sex_female baseline sensitivity)
else
    ANALYSES=("$@")
fi

# ---------------------------------------------------------------------------
# Helper: run a step with timing
# ---------------------------------------------------------------------------
run_step() {
    local name="$1"
    shift
    echo ""
    echo "------------------------------------------------------------"
    echo "  STARTING: $name"
    echo "  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------------------------"
    local t0=$SECONDS
    "$@"
    local elapsed=$((SECONDS - t0))
    echo ""
    echo "  DONE: $name (${elapsed}s)"
}

# ---------------------------------------------------------------------------
# ANALYSIS 1 & 2: Sex-stratified RF+RFECV+SHAP pipeline
# ---------------------------------------------------------------------------
for analysis in "${ANALYSES[@]}"; do
    case "$analysis" in
        sex_male)
            run_step "Sex-stratified pipeline — MALE" \
                python pipeline/sex_stratified_pipeline.py \
                    --data "$DATA_FILE" \
                    --sex male
            ;;
        sex_female)
            run_step "Sex-stratified pipeline — FEMALE" \
                python pipeline/sex_stratified_pipeline.py \
                    --data "$DATA_FILE" \
                    --sex female
            ;;
        baseline)
            run_step "Demographics-only baseline model" \
                python pipeline/baseline_pipeline.py \
                    --data "$DATA_FILE"
            ;;
        sensitivity)
            run_step "Global GM sensitivity analysis" \
                python pipeline/sensitivity_pipeline.py \
                    --data "$DATA_FILE"
            ;;
        *)
            echo "[WARN] Unknown analysis: $analysis (skipping)"
            ;;
    esac
done

echo ""
echo "============================================================"
echo "  All requested analyses complete."
echo "  End: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
