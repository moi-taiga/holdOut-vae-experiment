#!/usr/bin/env python3
"""Compare individual KL divergence samples by class directly from metadata.

This script scans a results tree directly for `states/meta*_eval.pkl` files,
extracts the raw per-sample values, evaluates class visibility against the 
training data, and writes:

- a merged CSV of all extracted samples
- a single boxplot comparison showing sample distributions per class

Examples:
  python compare_kl_pkl.py --results-root results
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


def find_eval_pickles(results_root: Path) -> list[Path]:
    """Find eval metadata pickle files below the results tree."""
    pattern = "*/states/meta*_eval.pkl"
    return sorted(results_root.glob(pattern))


def build_label(file_path: Path, results_root: Path) -> str:
    """Return a compact legend label for a file."""
    try:
        run_name = file_path.relative_to(results_root).parts[0]
    except ValueError:
        run_name = file_path.parent.parent.name
    return run_name


def shorten_class_name(name: str) -> str:
    """Shorten long synthetic class names."""
    replacements = {
        "synthetic_fully_random": "full_rnd",
        "synthetic_cell_wise": "cell_wise",
        "synthetic_gene_wise": "randomised",
    }

    for old, new in replacements.items():
        name = name.replace(old, new)

    return name


def mark_unseen_eval_classes(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add '_unseen' or '_train' suffixes based on training data presence."""
    train_classes = set(train_df["class"].astype(str))

    eval_df = eval_df.copy()

    eval_df["class"] = eval_df["class"].astype(str).apply(
        lambda x: f"{x}_unseen"
        if x not in train_classes
        else f"{x}_train"
    )

    return eval_df


def load_pkl_samples(
    pkl_paths: list[Path],
    results_root: Path,
    class_col: str = "id",
    kl_col: str = "kl_sample",
) -> pd.DataFrame:
    """Load eval samples directly from pickle files and mark unseen classes."""
    frames: list[pd.DataFrame] = []

    for eval_path in pkl_paths:
        train_path = eval_path.with_name(
            eval_path.name.replace("_eval.pkl", ".pkl")
        )

        if not train_path.exists():
            print(
                f"Missing train pickle for {eval_path}",
                file=sys.stderr,
            )
            continue

        try:
            train_df = pd.read_pickle(train_path)
            eval_df = pd.read_pickle(eval_path)
        except Exception as exc:
            print(
                f"Failed to read pair ({train_path}, {eval_path}): {exc}",
                file=sys.stderr,
            )
            continue

        if class_col not in train_df.columns:
            print(
                f"Skipping {train_path}; missing class column '{class_col}'",
                file=sys.stderr,
            )
            continue

        if class_col not in eval_df.columns or kl_col not in eval_df.columns:
            print(
                f"Skipping {eval_path}; expected columns: {class_col}, {kl_col}",
                file=sys.stderr,
            )
            continue

        train_df = train_df.rename(columns={class_col: "class"})
        eval_df = eval_df.rename(columns={class_col: "class", kl_col: "kl"})

        eval_df = mark_unseen_eval_classes(
            train_df=train_df,
            eval_df=eval_df,
        )

        eval_df["class"] = (
            eval_df["class"]
            .astype(str)
            .apply(shorten_class_name)
        )

        frame = eval_df.loc[:, ["class", "kl"]].copy()

        frame["source"] = build_label(eval_path, results_root)
        frame["source_file"] = eval_path.name
        frame["file_path"] = str(eval_path)

        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=[
                "class",
                "kl",
                "source",
                "source_file",
                "file_path",
            ]
        )

    combined = pd.concat(frames, ignore_index=True)

    combined["kl"] = pd.to_numeric(
        combined["kl"],
        errors="coerce",
    )

    combined = combined.dropna(subset=["class", "kl"])

    return combined


def filter_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unwanted synthetic class groups from plotting."""
    if df.empty:
        return df

    exclude_prefixes = (
        "cell_wise",
        "full_rnd",
    )

    mask = ~df["class"].astype(str).str.startswith(exclude_prefixes)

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
        df.groupby("class", as_index=False)["kl"]
        .median()
        .sort_values("kl", ascending=True)["class"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    data_by_class = [
        df.loc[df["class"] == cls, "kl"]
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
        patch.set_facecolor(colors[idx % len(colors)])
        patch.set_alpha(0.8)

    ax.set_xlabel("Cell type")
    ax.set_ylabel("KL divergence")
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
    parser = argparse.ArgumentParser(description="Compare raw KL divergence samples by class directly from metadata pickles")
    parser.add_argument("--results-root", type=Path, default=Path("results"), help="Root results directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to write outputs (default: <results-root>/KL_measure)")
    args = parser.parse_args()

    results_root = args.results_root
    if not results_root.exists():
        print(f"Results root not found: {results_root}", file=sys.stderr)
        return 2

    output_dir = args.output_dir or (results_root / "KL_measure")
    output_dir.mkdir(parents=True, exist_ok=True)

    pkl_files = find_eval_pickles(results_root)
    if not pkl_files:
        print(
            f"No evaluation pickle files found under {results_root}. "
            f"Expected files like */states/meta*_eval.pkl",
            file=sys.stderr,
        )
        return 3

    combined = load_pkl_samples(pkl_files, results_root)
    combined = filter_classes(combined)
    
    if combined.empty:
        print("Found pickle files, but none contained usable data", file=sys.stderr)
        return 4

    combined_out = output_dir / "all_eval_kl_samples_comparison.csv"
    combined.sort_values(["class", "source"], inplace=True)
    combined.to_csv(combined_out, index=False)

    plot_out = output_dir / "all_eval_kl_samples_comparison.png"
    title = "Eval Sample KL divergence by class across runs"
    make_plots(combined, plot_out, title)

    print("Wrote:", combined_out)
    print("Wrote:", plot_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())