# -*- coding: utf-8 -*-
"""
run_parallel.py — parallel analysis runner (Windows-compatible)
================================================================
Launches all supplementary analyses simultaneously as separate
subprocesses. Each writes to its own output directory, so there are
no file conflicts.

Parallelism rationale
---------------------
  - pipeline/sex_stratified_pipeline.py --sex male    → output/{timestamp}/sex_male/
  - pipeline/sex_stratified_pipeline.py --sex female  → output/{timestamp}/sex_female/
  - pipeline/sex_stratified_pipeline.py                → output/{timestamp}/sex_all/ (combined)
  - pipeline/baseline_pipeline.py                     → output_baseline/{timestamp}/baseline/
  - pipeline/sensitivity_pipeline.py               → output_sensitivity/{timestamp}/sensitivity/

Logs are organized by timestamp (logs/{timestamp}/) for easy review and tracking
across multiple runs.

All pipelines read neuro_crash_features.xlsx but never write to it, so
simultaneous reads are safe. Total wall time is roughly equal to the
longest single analysis, rather than the sum of all five.

Usage
-----
    cd code-availability-nc
    python runners/run_parallel.py

    # Run a subset
    python run_parallel.py sex_male sex_female
    python run_parallel.py sex_combined baseline sensitivity

    # Dry run (print commands without executing)
    python run_parallel.py --dry-run

Requirements
------------
    neuro_crash_features.xlsx must be present in this directory.
    Copy it first:
        copy ..\\data\\neuro_crash_features.xlsx .
"""

import os
import sys
import time
import argparse
import subprocess
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)  # one level up from runners/

# ---------------------------------------------------------------------------
# Analysis definitions
# ---------------------------------------------------------------------------
ALL_ANALYSES = {
    'sex_male': {
        'label': 'Sex-stratified pipeline — MALE',
        'cmd':   [sys.executable, os.path.join('pipeline', 'sex_stratified_pipeline.py'), '--sex', 'male'],
        'log':   'run_sex_male.log',
    },
    'sex_female': {
        'label': 'Sex-stratified pipeline — FEMALE',
        'cmd':   [sys.executable, os.path.join('pipeline', 'sex_stratified_pipeline.py'), '--sex', 'female'],
        'log':   'run_sex_female.log',
    },
    'sex_combined': {
        'label': 'Sex-stratified pipeline — COMBINED (all participants)',
        'cmd':   [sys.executable, os.path.join('pipeline', 'sex_stratified_pipeline.py')],
        'log':   'run_sex_combined.log',
    },
    'baseline': {
        'label': 'Demographics-only baseline',
        'cmd':   [sys.executable, os.path.join('pipeline', 'baseline_pipeline.py')],
        'log':   'run_baseline.log',
    },
    'sensitivity': {
        'label': 'Global GM sensitivity analysis',
        'cmd':   [sys.executable, os.path.join('pipeline', 'sensitivity_pipeline.py')],
        'log':   'run_sensitivity.log',
    },
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Run supplementary analyses in parallel'
    )
    parser.add_argument(
        'analyses', nargs='*',
        default=list(ALL_ANALYSES.keys()),
        help='Which analyses to run (default: all five). '
             'Choices: sex_male sex_female sex_combined baseline sensitivity'
    )
    parser.add_argument(
        '--bootstraps', type=int, default=None,
        help='Number of bootstrap iterations (default: 20). '
             'Passed to all pipelines that support it.'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print commands without executing'
    )
    args = parser.parse_args()
    
    # Validate analyses
    valid_choices = set(ALL_ANALYSES.keys())
    invalid = [a for a in args.analyses if a not in valid_choices]
    if invalid:
        parser.error(f"invalid analysis choices: {invalid}. "
                     f"Choose from: {', '.join(sorted(valid_choices))}")
    
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Validate data file
    data_file = os.path.join(REPO_ROOT, 'data', 'neuro_crash_features.xlsx')
    if not os.path.isfile(data_file):
        print('[ERROR] data/neuro_crash_features.xlsx not found in the repository root.')
        print('  Place the data file at: data/neuro_crash_features.xlsx')
        sys.exit(1)

    # Create logs directory with timestamp
    _stamp = datetime.now().strftime("%Y%m%d_%H%M")
    logs_dir = os.path.join(REPO_ROOT, 'logs', _stamp)
    os.makedirs(logs_dir, exist_ok=True)

    to_run = [k for k in ALL_ANALYSES if k in args.analyses]

    print('=' * 64)
    print('  code-availability-nc — parallel runner')
    print(f'  Start: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  Analyses: {", ".join(to_run)}')
    if args.bootstraps:
        print(f'  Bootstraps: {args.bootstraps}')
    print(f'  Mode: {"DRY RUN" if args.dry_run else "LIVE"}')
    print(f'  Logs: {logs_dir}')
    print('=' * 64)

    if args.dry_run:
        for key in to_run:
            cfg = ALL_ANALYSES[key]
            cmd = list(cfg['cmd'])  # Make a copy
            if args.bootstraps:
                cmd.extend(['--bootstraps', str(args.bootstraps)])
            log_path = os.path.join(logs_dir, cfg['log'])
            print(f'\n  [{key}]  {" ".join(cmd)}')
            print(f'          log → {log_path}')
        print()
        return

    # Launch all selected analyses simultaneously
    processes = {}
    log_handles = {}
    start_times = {}

    for key in to_run:
        cfg = ALL_ANALYSES[key]
        cmd = list(cfg['cmd'])  # Make a copy
        if args.bootstraps:
            cmd.extend(['--bootstraps', str(args.bootstraps)])
        
        log_path = os.path.join(logs_dir, cfg['log'])
        fh = open(log_path, 'w', encoding='utf-8', buffering=1)
        log_handles[key] = fh

        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
        processes[key] = proc
        start_times[key] = time.time()
        print(f'  [STARTED] {cfg["label"]}')
        print(f'            PID {proc.pid} | log: {cfg["log"]}')

    print()
    print('  All processes running. Waiting for completion...')
    print(f'  (Check logs in: {logs_dir})')
    print()

    # Poll until all done
    done = set()
    results = {}

    while len(done) < len(processes):
        for key, proc in processes.items():
            if key in done:
                continue
            ret = proc.poll()
            if ret is not None:
                elapsed = time.time() - start_times[key]
                done.add(key)
                results[key] = ret
                status = 'OK' if ret == 0 else f'FAILED (exit {ret})'
                print(f'  [{status}] {ALL_ANALYSES[key]["label"]}  '
                      f'({elapsed/60:.1f} min)')
        if len(done) < len(processes):
            time.sleep(15)

    # Close log file handles
    for fh in log_handles.values():
        fh.close()

    # Summary
    total_elapsed = max(time.time() - start_times[k] for k in to_run)
    n_ok     = sum(1 for r in results.values() if r == 0)
    n_failed = len(results) - n_ok

    print()
    print('=' * 64)
    print(f'  Completed: {n_ok}/{len(results)} analyses succeeded')
    if n_failed:
        failed_keys = [k for k, r in results.items() if r != 0]
        print(f'  FAILED:    {", ".join(failed_keys)}')
        print(f'  Logs dir:  {logs_dir}')
    print(f'  Wall time: {total_elapsed/60:.1f} min')
    print(f'  End: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  All logs: {logs_dir}')
    print('=' * 64)

    sys.exit(0 if n_failed == 0 else 1)


if __name__ == '__main__':
    main()
