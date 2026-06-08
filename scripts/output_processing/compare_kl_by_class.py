#!/usr/bin/env python3
"""Compare KL divergence by class across all run summaries.

This script scans a results tree for `KL_measure/*_eval_kl_by_class.csv` files,
combines the per-class summary rows, and writes:

- a merged CSV of all source files
- a single boxplot comparison with linear and log y-axis panels

Examples:
  python compare_kl_by_class.py --results-root results
  python compare_kl_by_class.py --results-root results --include-non-eval
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


def find_summary_files(results_root: Path, include_non_eval: bool = False) -> list[Path]:
    """Find KL summary CSV files below the results tree."""
    if include_non_eval:
        pattern = "*/KL_measure/*_kl_by_class.csv"
    else:
        pattern = "*/KL_measure/*_eval_kl_by_class.csv"
    return sorted(results_root.glob(pattern))


def build_label(csv_path: Path, results_root: Path) -> str:
    """Return a compact legend label for a CSV file."""
    try:
        run_name = csv_path.relative_to(results_root).parts[0]
    except ValueError:
        run_name = csv_path.parent.parent.name
    return run_name


def load_summaries(csv_paths: list[Path], results_root: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in csv_paths:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"Failed to read {csv_path}: {exc}", file=sys.stderr)
            continue

        if "class" not in df.columns or "mean" not in df.columns:
            print(f"Skipping {csv_path}; expected columns: class, mean", file=sys.stderr)
            continue

        frame = df.loc[:, ["class", "mean"]].copy()
        frame["source"] = build_label(csv_path, results_root)
        frame["source_file"] = csv_path.name
        frame["csv_path"] = str(csv_path)
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["class", "mean", "source", "source_file", "csv_path"])

    combined = pd.concat(frames, ignore_index=True)
    combined["mean"] = pd.to_numeric(combined["mean"], errors="coerce")
    combined = combined.dropna(subset=["class", "mean"])
    return combined


def make_plots(df: pd.DataFrame, output_png: Path, title: str, linear_only: bool = False) -> None:
    """Create boxplots across runs for each class.

    If `linear_only` is True, create a single linear-scale plot. Otherwise create
    a two-panel figure with linear and log y-axes.
    """
    if df.empty:
        raise ValueError("No valid data to plot")

    class_order = (
        df.groupby("class", as_index=False)["mean"]
        .mean()
        .sort_values("mean", ascending=True)["class"]
        .tolist()
    )
    if linear_only:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharex=True)
    data_by_class = [df.loc[df["class"] == cls, "mean"].dropna().astype(float).tolist() for cls in class_order]
    colors = plt.cm.Set3.colors

    for ax in axes:
        bp = ax.boxplot(
            data_by_class,
            labels=class_order,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.6},
            boxprops={"linewidth": 1.2},
            whiskerprops={"linewidth": 1.2},
            capprops={"linewidth": 1.2},
        )
        for idx, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(colors[idx % len(colors)])
            patch.set_alpha(0.8)
        ax.set_xlabel("Cell type")
        ax.set_ylabel("Mean KL divergence across runs")
        ax.grid(True, alpha=0.25, axis="y")
        ax.tick_params(axis="x", rotation=45)

    if linear_only:
        axes[0].set_title("Linear scale")
    else:
        axes[0].set_title("Linear scale")
        axes[1].set_title("Log scale")
        axes[1].set_yscale("log")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_png, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare KL divergence by class across runs")
    parser.add_argument("--results-root", type=Path, default=Path("results"), help="Root results directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to write outputs (default: <results-root>/KL_measure)")
    parser.add_argument("--include-non-eval", action="store_true", help="Include non-eval KL summary CSV files too")
    parser.add_argument("--linear-only", action="store_true", help="Produce only the linear-scale plot (no log panel)")
    args = parser.parse_args()

    results_root = args.results_root
    if not results_root.exists():
        print(f"Results root not found: {results_root}", file=sys.stderr)
        return 2

    output_dir = args.output_dir or (results_root / "KL_measure")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_files = find_summary_files(results_root, include_non_eval=args.include_non_eval)
    if not summary_files:
        print(
            f"No KL summary CSV files found under {results_root}. "
            f"Expected files like */KL_measure/*_eval_kl_by_class.csv",
            file=sys.stderr,
        )
        return 3

    combined = load_summaries(summary_files, results_root)
    if combined.empty:
        print("Found summary files, but none contained usable data", file=sys.stderr)
        return 4

    combined_out = output_dir / ("all_kl_by_class_comparison.csv" if args.include_non_eval else "all_eval_kl_by_class_comparison.csv")
    combined.sort_values(["class", "source"], inplace=True)
    combined.to_csv(combined_out, index=False)

    if args.linear_only:
        plot_name = ("all_kl_by_class_comparison_linear.png" if args.include_non_eval else "all_eval_kl_by_class_comparison_linear.png")
    else:
        plot_name = ("all_kl_by_class_comparison.png" if args.include_non_eval else "all_eval_kl_by_class_comparison.png")
    plot_out = output_dir / plot_name
    title = "KL divergence by class across runs" if args.include_non_eval else "Eval KL divergence by class across runs"
    make_plots(combined, plot_out, title, linear_only=args.linear_only)

    print("Wrote:", combined_out)
    print("Wrote:", plot_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())