#!/usr/bin/env python3
"""Extract KL divergence values from saved run metadata and write CSVs.

Usage examples:
  python extract_kl.py --results results/results_988064_14_38_04_06_2026

This searches the `states/` directory under the given results folder for
`meta_*.pkl` or `meta_*_eval.pkl`, loads the pandas DataFrame, expects a
`kl_sample` column and an `id` column (class label), and writes two CSVs:
- <prefix>_kl_samples.csv : per-sample rows with filename,id,kl_sample
- <prefix>_kl_by_class.csv : per-class summary statistics (count,mean,std,var,median)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


def find_meta_pickle(states_dir: Path) -> Path | None:
    # Prefer eval meta if present
    eval_candidates = sorted(states_dir.glob('meta*_eval.pkl'))
    if eval_candidates:
        return eval_candidates[-1]
    candidates = sorted(states_dir.glob('meta_*.pkl'))
    if candidates:
        return candidates[-1]
    return None


def main() -> int:
    p = argparse.ArgumentParser(description='Extract KL samples from run meta files')
    p.add_argument('--results', '-r', type=Path, required=True, help='Path to results/<run> folder')
    p.add_argument('--class-col', type=str, default='id', help='Column name for class labels (default: id)')
    p.add_argument('--kl-col', type=str, default='kl_sample', help='Column name for KL values (default: kl_sample)')
    p.add_argument('--out-prefix', type=str, default=None, help='Output prefix for CSV files (default: <run>)')
    args = p.parse_args()

    results_dir = args.results
    states_dir = results_dir / 'states'
    if not states_dir.exists():
        print('States directory not found:', states_dir, file=sys.stderr)
        return 2

    meta_path = find_meta_pickle(states_dir)
    if meta_path is None:
        print('No meta_*.pkl found in', states_dir, file=sys.stderr)
        return 3

    df = pd.read_pickle(meta_path)

    if args.class_col not in df.columns:
        print(f"Class column '{args.class_col}' not found in meta file; available columns: {list(df.columns)}", file=sys.stderr)
        return 4

    if args.kl_col not in df.columns:
        print(f"KL column '{args.kl_col}' not found in meta file; available columns: {list(df.columns)}", file=sys.stderr)
        return 5

    out_prefix = args.out_prefix or results_dir.name

    samples_out = results_dir / f"{out_prefix}_kl_samples.csv"
    summary_out = results_dir / f"{out_prefix}_kl_by_class.csv"

    # Prepare per-sample CSV
    cols = []
    for c in ('filename', args.class_col, args.kl_col):
        if c in df.columns:
            cols.append(c)

    if not cols:
        # fallback: include at least class and kl
        cols = [args.class_col, args.kl_col]

    df_samples = df.loc[:, cols].copy()
    df_samples = df_samples.rename(columns={args.class_col: 'class', args.kl_col: 'kl'})
    df_samples.to_csv(samples_out, index=False)

    # Per-class summary
    grouped = df_samples.groupby('class')['kl']
    summary = grouped.agg(count='count', mean='mean', std='std', var='var', median='median')
    summary.to_csv(summary_out)

    print('Wrote:', samples_out)
    print('Wrote:', summary_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
