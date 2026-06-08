#!/usr/bin/env python3
"""Create synthetic cell types by resampling ScaleBioPBMC expression values.

This script generates three synthetic cell types, each with 500 cells:

* ``synthetic_gene_wise``: each gene is resampled independently from its
  empirical distribution across all source cells.
* ``synthetic_cell_wise``: each synthetic cell is built by resampling from the
  empirical distribution of a randomly chosen source cell across genes.
* ``synthetic_fully_random``: every entry is resampled from the global empirical
  distribution of the expression matrix.

The intent is to provide three randomized controls that progressively destroy
gene-wise structure, cell-wise structure, or both while keeping values on the
same scale as the source matrix.
"""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


LOGGER = logging.getLogger("make_randomised_gene_expression")

DEFAULT_INPUT_PATH = Path(
    "/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/"
    "ScaleBioPBMC_qc.h5ad"
)
DEFAULT_OUTPUT_PATH = Path(
    "/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/"
    "ScaleBioPBMC_qc_randomised_gene_expression.h5ad"
)
DEFAULT_CELLS_PER_TYPE = 500

GENE_WISE_LABEL = "synthetic_gene_wise"
CELL_WISE_LABEL = "synthetic_cell_wise"
FULL_RANDOM_LABEL = "synthetic_fully_random"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate three synthetic cell types from ScaleBioPBMC by resampling "
            "gene-wise, cell-wise, and globally from the source expression matrix."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the source ScaleBioPBMC h5ad file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Where to write the synthetic h5ad file.",
    )
    parser.add_argument(
        "--cells-per-type",
        type=int,
        default=DEFAULT_CELLS_PER_TYPE,
        help="Number of synthetic cells to generate for each randomized cell type.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for reproducible resampling.",
    )
    return parser.parse_args()


def _sample_from_sparse_feature(
    feature_values: np.ndarray,
    population_size: int,
    sample_size: int,
    rng: np.random.Generator,
    dtype: np.dtype,
) -> np.ndarray:
    """Sample from a feature distribution represented by sparse nonzero values.

    ``feature_values`` should contain only the stored nonzero values when the
    source matrix is sparse. The helper treats the missing mass as zeros, which
    matches the empirical distribution of a sparse expression vector.
    """

    sampled = np.zeros(sample_size, dtype=dtype)
    if sample_size == 0 or population_size == 0:
        return sampled

    if feature_values.size == 0:
        return sampled

    if feature_values.size == population_size:
        return rng.choice(feature_values, size=sample_size, replace=True).astype(dtype, copy=False)

    nonzero_probability = feature_values.size / population_size
    nonzero_mask = rng.random(sample_size) < nonzero_probability

    if nonzero_mask.any():
        sampled[nonzero_mask] = rng.choice(
            feature_values,
            size=int(nonzero_mask.sum()),
            replace=True,
        ).astype(dtype, copy=False)

    return sampled


def _make_obs(labels: list[str], cells_per_type: int) -> pd.DataFrame:
    obs_rows = []
    obs_names = []
    for label in labels:
        for index in range(cells_per_type):
            obs_rows.append(
                {
                    "celltype_level_1": label,
                    "cell_type": label,
                    "synthetic_scheme": label,
                    "is_synthetic": True,
                }
            )
            obs_names.append(f"{label}_{index:04d}")

    obs = pd.DataFrame(obs_rows, index=obs_names)
    obs["celltype_level_1"] = pd.Categorical(
        obs["celltype_level_1"], categories=labels, ordered=False
    )
    obs["cell_type"] = pd.Categorical(obs["cell_type"], categories=labels, ordered=False)
    obs["synthetic_scheme"] = pd.Categorical(
        obs["synthetic_scheme"], categories=labels, ordered=False
    )
    return obs


def _sample_gene_wise(
    csc_matrix: sparse.csc_matrix,
    rng: np.random.Generator,
    cells_per_type: int,
) -> np.ndarray:
    n_obs, n_vars = csc_matrix.shape
    synthetic = np.zeros((cells_per_type, n_vars), dtype=csc_matrix.dtype)

    for gene_index in range(n_vars):
        start = csc_matrix.indptr[gene_index]
        end = csc_matrix.indptr[gene_index + 1]
        feature_values = csc_matrix.data[start:end]
        synthetic[:, gene_index] = _sample_from_sparse_feature(
            feature_values=feature_values,
            population_size=n_obs,
            sample_size=cells_per_type,
            rng=rng,
            dtype=csc_matrix.dtype,
        )

    return synthetic


def _sample_cell_wise(
    csr_matrix: sparse.csr_matrix,
    rng: np.random.Generator,
    cells_per_type: int,
) -> np.ndarray:
    n_obs, n_vars = csr_matrix.shape
    synthetic = np.zeros((cells_per_type, n_vars), dtype=csr_matrix.dtype)

    for synthetic_index in range(cells_per_type):
        source_row = int(rng.integers(n_obs))
        start = csr_matrix.indptr[source_row]
        end = csr_matrix.indptr[source_row + 1]
        feature_values = csr_matrix.data[start:end]
        synthetic[synthetic_index, :] = _sample_from_sparse_feature(
            feature_values=feature_values,
            population_size=n_vars,
            sample_size=n_vars,
            rng=rng,
            dtype=csr_matrix.dtype,
        )

    return synthetic


def _sample_fully_random(
    source_matrix: sparse.csr_matrix,
    rng: np.random.Generator,
    shape: Tuple[int, int],
) -> np.ndarray:
    n_obs, n_vars = source_matrix.shape
    synthetic_size = shape[0] * shape[1]
    source_population = n_obs * n_vars

    sampled = _sample_from_sparse_feature(
        feature_values=source_matrix.data,
        population_size=source_population,
        sample_size=synthetic_size,
        rng=rng,
        dtype=source_matrix.dtype,
    )
    return sampled.reshape(shape)


def _stack_synthetic_blocks(blocks: list[np.ndarray]) -> sparse.csr_matrix:
    sparse_blocks = [sparse.csr_matrix(block) for block in blocks]
    return sparse.vstack(sparse_blocks, format="csr")


def build_synthetic_adata(source: ad.AnnData, cells_per_type: int, seed: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)

    if sparse.issparse(source.X):
        source_csr = source.X.tocsr(copy=False)
        source_csc = source.X.tocsc(copy=False)
        gene_wise = _sample_gene_wise(source_csc, rng, cells_per_type)
        cell_wise = _sample_cell_wise(source_csr, rng, cells_per_type)
        fully_random = _sample_fully_random(source_csr, rng, (cells_per_type, source.n_vars))
        synthetic_x = _stack_synthetic_blocks([gene_wise, cell_wise, fully_random])
    else:
        dense_x = np.asarray(source.X)
        gene_wise = np.zeros((cells_per_type, source.n_vars), dtype=dense_x.dtype)
        for gene_index in range(source.n_vars):
            gene_wise[:, gene_index] = rng.choice(
                dense_x[:, gene_index], size=cells_per_type, replace=True
            )

        cell_wise = np.zeros((cells_per_type, source.n_vars), dtype=dense_x.dtype)
        for synthetic_index in range(cells_per_type):
            source_row = int(rng.integers(source.n_obs))
            cell_wise[synthetic_index, :] = rng.choice(
                dense_x[source_row, :], size=source.n_vars, replace=True
            )

        fully_random = rng.choice(dense_x.reshape(-1), size=cells_per_type * source.n_vars, replace=True)
        fully_random = fully_random.reshape(cells_per_type, source.n_vars)
        synthetic_x = _stack_synthetic_blocks([gene_wise, cell_wise, fully_random])

    labels = [GENE_WISE_LABEL, CELL_WISE_LABEL, FULL_RANDOM_LABEL]
    obs = _make_obs(labels, cells_per_type)

    synthetic = ad.AnnData(
        X=synthetic_x,
        obs=obs,
        var=source.var.copy(),
    )

    synthetic.uns["synthetic_expression_generation"] = {
        "source_file": str(source.filename) if getattr(source, "filename", None) else None,
        "cells_per_type": cells_per_type,
        "seed": seed,
        "labels": labels,
        "description": (
            "Synthetic cell types generated by gene-wise, cell-wise, and fully random "
            "resampling from the source expression matrix."
        ),
    }

    return synthetic


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    LOGGER.info("Loading source AnnData from %s", args.input)
    source = ad.read_h5ad(args.input)
    LOGGER.info("Source shape: %s", source.shape)
    LOGGER.info("Source matrix type: %s", type(source.X).__name__)

    synthetic = build_synthetic_adata(source, args.cells_per_type, args.seed)
    LOGGER.info("Synthetic shape: %s", synthetic.shape)
    LOGGER.info("Synthetic cell types: %s", list(synthetic.obs["cell_type"].cat.categories))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Writing synthetic AnnData to %s", args.output)
    synthetic.write_h5ad(args.output)


if __name__ == "__main__":
    main()