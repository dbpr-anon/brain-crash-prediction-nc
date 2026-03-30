# -*- coding: utf-8 -*-
"""
run_postprocess_all.py — Master post-processing runner
=============================================================
Calls all post-processing scripts in sequence and collects their outputs
into a single timestamped directory under postprocessed/.

Scripts called (in order):
  1. postprocess_summary_tables.py      — ST20-ST33: reformat existing tables (A1-A3, E1, F1, G1, H1)
  2. postprocess_calibration_all_ages.py — full calibration all age x crash (SupTable12 fix)
  3. postprocess_sex_comparison.py      — B1-B3: male vs female per cell
  4. postprocess_prauc_stat_tests.py    — C1-C2: within-sex PR-AUC age comparisons
  5. postprocess_shap_analysis.py       — D1-D4: SHAP overlap and direction
  6. postprocess_combined_comparison.py — I1-I2: combined vs sex-stratified (skip if not ready)

Each script writes to its own subdirectory under postprocessed/{timestamp}/.
Skipping --skip-combined will omit script 6 (for when combined run is not yet done).

Usage:
  cd code-availability-nc
  python run_postprocess_all.py                         # run all available (skip combined)
  python run_postprocess_all.py --include-combined      # also run combined comparison
  python run_postprocess_all.py --only summary shap     # run only specific modules
  python run_postprocess_all.py --dry-run               # show what would run
  python run_postprocess_all.py --combined-dir path/to/sex_all/rfecv-shap

Available module names:
  summary       postprocess_summary_tables.py
  calibration   postprocess_calibration_all_ages.py
  sex_compare   postprocess_sex_comparison.py
  prauc_tests   postprocess_prauc_stat_tests.py
  shap          postprocess_shap_analysis.py
  combined      postprocess_combined_comparison.py  (requires combined run)
"""

import os
import sys
import time
import argparse
import subprocess
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STAMP = "20260301_1942"

# Module definitions: name -> (script_file, needs_combined)
MODULES = {
    'summary':     ('postprocess_summary_tables.py',       False),
    'calibration': ('postprocess_calibration_all_ages.py', False),
    'sex_compare': ('postprocess_sex_comparison.py',       False),
    'prauc_tests': ('postprocess_prauc_stat_tests.py',     False),
    'shap':        ('postprocess_shap_analysis.py',        False),
    'combined':    ('postprocess_combined_comparison.py',  True),
}

MODULE_ORDER = ['summary', 'calibration', 'sex_compare', 'prauc_tests', 'shap', 'combined']


def parse_args():
    p = argparse.ArgumentParser(description="Run all post-processing scripts")
    p.add_argument('--only', nargs='+', choices=list(MODULES.keys()), default=None,
                   help='Run only these modules (default: all except combined)')
    p.add_argument('--include-combined', action='store_true',
                   help='Include combined comparison (only if combined run is done)')
    p.add_argument('--dry-run', action='store_true',
                   help='Print commands without executing')
    p.add_argument('--male-dir',     default=None,
                   help='Override male rfecv-shap directory')
    p.add_argument('--female-dir',   default=None,
                   help='Override female rfecv-shap directory')
    p.add_argument('--combined-dir', default=None,
                   help='Combined (sex_all) rfecv-shap directory')
    p.add_argument('--stamp',        default=DEFAULT_STAMP,
                   help=f'Run timestamp (default: {DEFAULT_STAMP})')
    return p.parse_args()


def build_cmd(script, args, shared_out_dir, extra_flags=None):
    """Build the command list for a script."""
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, script)]
    if args.male_dir:
        cmd += ['--male-dir', args.male_dir]
    if args.female_dir:
        cmd += ['--female-dir', args.female_dir]
    if args.combined_dir and 'combined' in script:
        cmd += ['--combined-dir', args.combined_dir]
    if extra_flags:
        cmd += extra_flags
    # Pass the shared output base so all modules write under the same timestamp
    # Each script creates its own subdirectory
    return cmd


def run_module(name, script, cmd, dry_run):
    """Run a single module. Returns (success, elapsed_sec)."""
    print(f'\n{"=" * 60}')
    print(f'  [{name}] {script}')
    print(f'  Command: {" ".join(cmd)}')
    if dry_run:
        return True, 0

    t0 = time.time()
    result = subprocess.run(cmd, cwd=SCRIPT_DIR)
    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f'  [{name}] OK ({elapsed:.0f}s)')
        return True, elapsed
    else:
        print(f'  [{name}] FAILED (exit {result.returncode})')
        return False, elapsed


def main():
    args = parse_args()

    # Determine which modules to run
    if args.only:
        to_run = args.only
    else:
        to_run = [m for m in MODULE_ORDER if not MODULES[m][1]]  # exclude combined by default
        if args.include_combined:
            to_run.append('combined')

    stamp = datetime.now().strftime('%Y%m%d_%H%M')

    print('=' * 60)
    print('  code-availability-nc - post-processing runner')
    print(f'  Start: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  Modules: {", ".join(to_run)}')
    print(f'  Output dir: postprocessed/{stamp}/')
    print(f'  Mode: {"DRY RUN" if args.dry_run else "LIVE"}')
    print('=' * 60)

    results = {}
    for name in to_run:
        script, needs_combined = MODULES[name]
        if needs_combined and not args.include_combined and 'combined' not in (args.only or []):
            print(f'\n  [SKIP] {name} — combined run not requested (use --include-combined)')
            continue

        cmd = build_cmd(script, args, stamp)
        ok, elapsed = run_module(name, script, cmd, args.dry_run)
        results[name] = (ok, elapsed)

    # Final summary
    print('\n' + '=' * 60)
    print('  Summary')
    print('=' * 60)
    n_ok     = sum(1 for ok, _ in results.values() if ok)
    n_failed = len(results) - n_ok
    for name, (ok, elapsed) in results.items():
        status = 'OK' if ok else 'FAILED'
        print(f'  [{status}] {name:20s}  {elapsed:.0f}s')

    print(f'\n  {n_ok}/{len(results)} modules succeeded')
    if n_failed:
        print(f'  {n_failed} module(s) failed — check output above')

    if not args.dry_run and n_ok > 0:
        print(f'\n  Results saved in: postprocessed/{stamp}/')
        print('  (each module has its own subdirectory)')

    # Print what to do next
    print('\n' + '=' * 60)
    print('  NEXT STEPS')
    print('=' * 60)
    if 'combined' not in to_run:
        print('  - When combined pipeline finishes:')
        print('      python run_postprocess_all.py --include-combined')
    print('  - Review postprocessed/ subdirectories for CSV outputs')
    print('  - Use ANALYSIS_PLAN.md Progress Tracker to mark completed items')
    print('  - Draft LaTeX for supplementary tables')


if __name__ == '__main__':
    main()
