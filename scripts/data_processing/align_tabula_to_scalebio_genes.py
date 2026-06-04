#!/usr/bin/env python3
"""Align the TabulaSapiens AnnData object to the ScaleBio gene set.

The output AnnData keeps the Tabula observations, but its variables are
reordered to match the ScaleBio gene order exactly. Any ScaleBio gene missing
from Tabula is added as a zero-expression column.
"""

import argparse
import logging
from pathlib import Path
from typing import Sequence

import anndata as ad
import numpy as np
from scipy import sparse


LOGGER = logging.getLogger("align_tabula_to_scalebio_genes")

DEFAULT_TABULA_PATH = Path(
    "/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/"
    "tabulaSapiensbroad_qcbroad_cellType_balanced.h5ad"
)
DEFAULT_SCALEBIO_PATH = Path(
    "/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/"
    "ScaleBioPBMC_qc.h5ad"
)
DEFAULT_OUTPUT_PATH = Path(
    "/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/"
    "tabulaSapiensbroad_qcbroad_cellType_balanced_aligned_to_ScaleBioPBMC_qc.h5ad"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter and reorder the TabulaSapiens h5ad so that its genes match "
            "the ScaleBioPBMC gene set exactly."
        )
    )
    parser.add_argument(
        "--tabula",
        type=Path,
        default=DEFAULT_TABULA_PATH,
        help="Path to the TabulaSapiens h5ad file.",
    )
    parser.add_argument(
        "--scalebio",
        type=Path,
        default=DEFAULT_SCALEBIO_PATH,
        help="Path to the ScaleBioPBMC h5ad file that defines the target gene order.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Where to write the aligned TabulaSapiens h5ad file.",
    )
    return parser.parse_args()


def build_target_matrix(
    source_matrix,
    source_genes: Sequence[str],
    target_genes: Sequence[str],
):
    source_index = {gene: idx for idx, gene in enumerate(source_genes)}
    source_positions = [source_index.get(gene) for gene in target_genes]

    if not target_genes:
        return source_matrix[:, :0]

    blocks = []
    cursor = 0
    n_obs = source_matrix.shape[0]

    while cursor < len(target_genes):
        source_position = source_positions[cursor]

        if source_position is None:
            run_end = cursor + 1
            while run_end < len(target_genes) and source_positions[run_end] is None:
                run_end += 1

            width = run_end - cursor
            if sparse.issparse(source_matrix):
                blocks.append(sparse.csr_matrix((n_obs, width), dtype=source_matrix.dtype))
            else:
                blocks.append(np.zeros((n_obs, width), dtype=source_matrix.dtype))
            cursor = run_end
            continue

        run_end = cursor + 1
        run_positions = [source_position]
        while run_end < len(target_genes) and source_positions[run_end] is not None:
            run_positions.append(source_positions[run_end])
            run_end += 1

        blocks.append(source_matrix[:, run_positions])
        cursor = run_end

    if sparse.issparse(source_matrix):
        return sparse.hstack(blocks, format="csr")

    return np.hstack(blocks)


def align_adata_to_reference(tabula: ad.AnnData, scalebio: ad.AnnData) -> ad.AnnData:
    target_genes = list(scalebio.var_names)
    source_genes = list(tabula.var_names)

    target_matrix = build_target_matrix(tabula.X, source_genes, target_genes)
    aligned = ad.AnnData(
        X=target_matrix,
        obs=tabula.obs.copy(),
        var=scalebio.var.copy(),
    )

    for layer_name, layer_matrix in tabula.layers.items():
        aligned.layers[layer_name] = build_target_matrix(layer_matrix, source_genes, target_genes)

    aligned.uns = tabula.uns.copy()
    aligned.obsm = tabula.obsm.copy()
    aligned.obsp = tabula.obsp.copy()

    return aligned


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    LOGGER.info("Loading TabulaSapiens from %s", args.tabula)
    LOGGER.info("Loading ScaleBioPBMC from %s", args.scalebio)
    tabula = ad.read_h5ad(args.tabula)
    scalebio = ad.read_h5ad(args.scalebio)

    tabula_genes = list(tabula.var_names)
    scalebio_genes = list(scalebio.var_names)
    tabula_gene_set = set(tabula_genes)
    scalebio_gene_set = set(scalebio_genes)

    shared_genes = tabula_gene_set.intersection(scalebio_gene_set)
    missing_from_tabula = [gene for gene in scalebio_genes if gene not in tabula_gene_set]
    extra_in_tabula = [gene for gene in tabula_genes if gene not in scalebio_gene_set]

    LOGGER.info("Tabula genes before alignment: %d", len(tabula_genes))
    LOGGER.info("ScaleBio genes: %d", len(scalebio_genes))
    LOGGER.info("Shared genes: %d", len(shared_genes))
    LOGGER.info("Genes missing from Tabula and filled with zeros: %d", len(missing_from_tabula))
    LOGGER.info("Genes present in Tabula but absent from ScaleBio: %d", len(extra_in_tabula))

    aligned = align_adata_to_reference(tabula, scalebio)

    LOGGER.info("Aligned Tabula genes after filtering: %d", aligned.n_vars)
    LOGGER.info("Aligned gene order exactly matches ScaleBio: %s", list(aligned.var_names) == scalebio_genes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Writing aligned dataset to %s", args.output)
    aligned.write_h5ad(args.output)


if __name__ == "__main__":
    main()