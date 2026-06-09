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

def shorten_class_name(name: str) -> str:
    """Shorten long synthetic class names."""

    replacements = {
        "synthetic_fully_random":
            "full_rnd",
        "synthetic_cell_wise":
            "cell_wise",
        "synthetic_gene_wise":
            "randomised",
    }

    for old, new in replacements.items():
        name = name.replace(old, new)

    return name

def mark_unseen_eval_classes(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add '_unseen' suffix to classes absent from training."""

    train_classes = set(train_df["class"].astype(str))

    eval_df = eval_df.copy()

    eval_df["class"] = eval_df["class"].astype(str).apply(
        lambda x: f"{x}_unseen"
        if x not in train_classes
        else x
    )

    return eval_df

def load_summaries(
    csv_paths: list[Path],
    results_root: Path,
) -> pd.DataFrame:
    """Load eval summaries and mark unseen classes."""

    frames: list[pd.DataFrame] = []

    for eval_path in csv_paths:

        train_path = eval_path.with_name(
            eval_path.name.replace(
                "_eval_kl_by_class.csv",
                "_kl_by_class.csv",
            )
        )

        if not train_path.exists():
            print(
                f"Missing train summary for {eval_path}",
                file=sys.stderr,
            )
            continue

        try:
            train_df = pd.read_csv(train_path)
            eval_df = pd.read_csv(eval_path)

        except Exception as exc:
            print(
                f"Failed to read pair "
                f"({train_path}, {eval_path}): {exc}",
                file=sys.stderr,
            )
            continue

        required_cols = {"class"}

        if not required_cols.issubset(train_df.columns):
            print(
                f"Skipping {train_path}; "
                f"missing 'class' column",
                file=sys.stderr,
            )
            continue

        if (
            "class" not in eval_df.columns
            or "mean" not in eval_df.columns
        ):
            print(
                f"Skipping {eval_path}; "
                f"expected columns: class, mean",
                file=sys.stderr,
            )
            continue

        eval_df = mark_unseen_eval_classes(
            train_df=train_df,
            eval_df=eval_df,
        )

        eval_df["class"] = (
            eval_df["class"]
            .astype(str)
            .apply(shorten_class_name)
        )

        frame = eval_df.loc[:, ["class", "mean"]].copy()

        frame["source"] = build_label(
            eval_path,
            results_root,
        )
        frame["source_file"] = eval_path.name
        frame["csv_path"] = str(eval_path)

        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=[
                "class",
                "mean",
                "source",
                "source_file",
                "csv_path",
            ]
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined["mean"] = pd.to_numeric(
        combined["mean"],
        errors="coerce",
    )

    combined = combined.dropna(
        subset=["class", "mean"]
    )

    return combined

def filter_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unwanted synthetic class groups from plotting."""

    if df.empty:
        return df

    exclude_prefixes = (
        "cell_wise",
        "full_rnd",
    )

    mask = ~df["class"].astype(str).str.startswith(
        exclude_prefixes
    )

    return df.loc[mask].copy()

def make_plots(
    df: pd.DataFrame,
    output_png: Path,
    title: str,
) -> None:
    """Create boxplots across runs for each class."""

    if df.empty:
        raise ValueError("No valid data to plot")

    class_order = (
        df.groupby("class", as_index=False)["mean"]
        .mean()
        .sort_values("mean", ascending=True)["class"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    data_by_class = [
        df.loc[df["class"] == cls, "mean"]
        .dropna()
        .astype(float)
        .tolist()
        for cls in class_order
    ]

    colors = plt.cm.Set3.colors

    bp = ax.boxplot(
        data_by_class,
        labels=class_order,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 1.6,
        },
        boxprops={"linewidth": 1.2},
        whiskerprops={"linewidth": 1.2},
        capprops={"linewidth": 1.2},
    )

    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(
            colors[idx % len(colors)]
        )
        patch.set_alpha(0.8)

    ax.set_xlabel("Cell type")
    ax.set_ylabel(
        "Mean KL divergence across runs"
    )
    ax.grid(
        True,
        alpha=0.25,
        axis="y",
    )
    ax.tick_params(
        axis="x",
        rotation=45,
    )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare KL divergence by class across runs")
    parser.add_argument("--results-root", type=Path, default=Path("results"), help="Root results directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to write outputs (default: <results-root>/KL_measure)")
    parser.add_argument("--include-non-eval", action="store_true", help="Include non-eval KL summary CSV files too")
    #parser.add_argument("--linear-only", action="store_true", help="Produce only the linear-scale plot (no log panel)")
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
    combined = filter_classes(combined)
    if combined.empty:
        print("Found summary files, but none contained usable data", file=sys.stderr)
        return 4

    combined_out = output_dir / ("all_kl_by_class_comparison.csv" if args.include_non_eval else "all_eval_kl_by_class_comparison.csv")
    combined.sort_values(["class", "source"], inplace=True)
    combined.to_csv(combined_out, index=False)

    plot_name = (
    "all_kl_by_class_comparison.png"
    if args.include_non_eval
    else "all_eval_kl_by_class_comparison.png"
    )
    plot_out = output_dir / plot_name
    title = "KL divergence by class across runs" if args.include_non_eval else "Eval KL divergence by class across runs"
    make_plots(combined, plot_out, title)

    print("Wrote:", combined_out)
    print("Wrote:", plot_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())