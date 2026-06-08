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
import matplotlib.pyplot as plt


def find_meta_pickles(states_dir: Path) -> list[Path]:
    # Return eval meta files first, then other meta files (most recent last)
    eval_candidates = sorted(states_dir.glob('meta*_eval.pkl'))
    other_candidates = sorted([p for p in states_dir.glob('meta_*.pkl') if p not in eval_candidates])
    return eval_candidates + other_candidates


def main() -> int:
    p = argparse.ArgumentParser(description='Extract KL samples from run meta files')
    p.add_argument('--results', '-r', type=Path, required=True, help='Path to results/<run> folder')
    p.add_argument('--class-col', type=str, default='id', help='Column name for class labels (default: id)')
    p.add_argument('--kl-col', type=str, default='kl_sample', help='Column name for KL values (default: kl_sample)')
    p.add_argument('--out-prefix', type=str, default=None, help='Output prefix for CSV files (default: <run>)')
    p.add_argument('--write-samples', action='store_true', help='Write per-sample CSV (disabled by default)')
    p.add_argument('--no-plot', dest='plot', action='store_false', help='Disable plotting of KL distributions')
    p.set_defaults(plot=True)
    args = p.parse_args()

    results_dir = args.results
    states_dir = results_dir / 'states'
    if not states_dir.exists():
        print('States directory not found:', states_dir, file=sys.stderr)
        return 2

    meta_paths = find_meta_pickles(states_dir)
    if not meta_paths:
        print('No meta_*.pkl found in', states_dir, file=sys.stderr)
        return 3

    out_prefix = args.out_prefix or results_dir.name
    kl_dir = results_dir / 'KL_measure'
    kl_dir.mkdir(parents=True, exist_ok=True)

    processed_any = False
    for meta_path in meta_paths:
        try:
            df = pd.read_pickle(meta_path)
        except Exception as e:
            print(f'Failed to read pickle {meta_path}: {e}', file=sys.stderr)
            continue

        if args.class_col not in df.columns or args.kl_col not in df.columns:
            print(f"Skipping {meta_path}; missing required columns. Available: {list(df.columns)}", file=sys.stderr)
            continue

        processed_any = True
        meta_stem = meta_path.stem
        # Prepare per-sample data
        cols = []
        for c in ('filename', args.class_col, args.kl_col):
            if c in df.columns:
                cols.append(c)

        if not cols:
            cols = [args.class_col, args.kl_col]

        df_samples = df.loc[:, cols].copy()
        df_samples = df_samples.rename(columns={args.class_col: 'class', args.kl_col: 'kl'})

        # Write per-sample CSV only if requested
        samples_out = kl_dir / f"{out_prefix}_{meta_stem}_kl_samples.csv"
        if args.write_samples:
            df_samples.to_csv(samples_out, index=False)
            print('Wrote:', samples_out)

        # Per-class summary
        grouped = df_samples.groupby('class')['kl']
        summary = grouped.agg(count='count', mean='mean', std='std', var='var', median='median')
        summary_out = kl_dir / f"{out_prefix}_{meta_stem}_kl_by_class.csv"
        summary.to_csv(summary_out)
        print('Wrote:', summary_out)

        # Plot per-class KL distributions (boxplot)
        if args.plot:
            try:
                plt.figure(figsize=(10, 6))
                # Use boxplot grouped by class
                df_samples.boxplot(column='kl', by='class', rot=45)
                plt.suptitle('')
                plt.title(f'KL by class ({meta_stem})')
                plt.xlabel('class')
                plt.ylabel('KL')
                plt.tight_layout()
                plot_out = kl_dir / f"{out_prefix}_{meta_stem}_kl_by_class.png"
                plt.savefig(plot_out)
                plt.close()
                print('Wrote:', plot_out)
            except Exception as e:
                print(f'Failed to plot KL for {meta_path}: {e}', file=sys.stderr)

    if not processed_any:
        print('No valid meta files processed (missing required columns?)', file=sys.stderr)
        return 4

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
