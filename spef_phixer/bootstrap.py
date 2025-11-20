from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from collections import Counter


def _compute_pair_scores(expr_mat: np.ndarray) -> np.ndarray:
    """Compute simple correlation-based scores for all gene pairs.

    Parameters
    ----------
    expr_mat : np.ndarray, shape (n_cells, n_genes)

    Returns
    -------
    scores : np.ndarray, shape (n_genes, n_genes)
        Symmetric matrix of correlation coefficients.
    """
    if expr_mat.shape[0] < 3:
        return np.zeros((expr_mat.shape[1], expr_mat.shape[1]), dtype=float)

    # Center and normalize
    X = expr_mat - expr_mat.mean(axis=0, keepdims=True)
    denom = np.sqrt((X ** 2).sum(axis=0, keepdims=True))
    denom[denom == 0] = 1.0
    Xn = X / denom

    # Correlation matrix
    corr = Xn.T @ Xn / (expr_mat.shape[0] - 1)
    np.fill_diagonal(corr, 0.0)
    return corr


def _enumerate_triplets(genes: List[str]) -> List[Tuple[str, str, str]]:
    triplets = []
    n = len(genes)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if len({i, j, k}) == 3:
                    triplets.append((genes[i], genes[j], genes[k]))
    return triplets


def run_bootstrap_triplets(
    mapped_long: pd.DataFrame,
    n_bootstrap: int = 200,
    min_cells_per_gene: int = 20,
    edge_threshold: float = 0.02,
    triplet_threshold: float = 0.05,
    work_dir=None,
) -> Dict[str, pd.DataFrame]:
    """Run a minimal bootstrap-based consensus estimation for gene triplets.

    This function is intentionally simplified:

    - It assumes `mapped_long` is a long-format table with columns:
        [cell_index, gene, expression]
    - In each bootstrap iteration, it resamples cells with replacement.
    - For each iteration, it computes a correlation matrix between genes.
    - It then constructs all ordered triplets (X, Y, Z), and scores each
      triplet by |corr(X,Y)| * |corr(Y,Z)|.
    - Across bootstrap iterations, it counts how often each triplet exceeds
      `triplet_threshold`, and defines:
        * representative_triplets: all triplets with non-zero frequency
        * consensus_triplets: triplets with frequency >= 0.5

    This is **not** the original φ-mixing SpeF-Phixer implementation,
    but a lightweight Jupyter-friendly analogue that you can replace.
    """
    required_cols = {"cell_index", "gene", "expression"}
    if not required_cols.issubset(mapped_long.columns):
        raise ValueError(
            f"mapped_long must contain columns: {required_cols}. "
            f"Current columns: {list(mapped_long.columns)}"
        )

    # Filter genes by minimal cell count
    gene_counts = mapped_long.groupby("gene")["cell_index"].nunique()
    kept_genes = gene_counts[gene_counts >= min_cells_per_gene].index.tolist()

    if len(kept_genes) < 3:
        raise ValueError(
            f"Not enough genes after filtering by min_cells_per_gene={min_cells_per_gene}. "
            f"Found only {len(kept_genes)} genes."
        )

    # Pivot to cell x gene matrix
    sub = mapped_long[mapped_long["gene"].isin(kept_genes)]
    mat = sub.pivot_table(
        index="cell_index",
        columns="gene",
        values="expression",
        aggfunc="mean",
    ).fillna(0.0)

    genes = mat.columns.tolist()
    expr_mat = mat.values
    n_cells, n_genes = expr_mat.shape

    if n_cells < 5:
        raise ValueError(f"Not enough cells for bootstrap: n_cells={n_cells}")

    rng = np.random.default_rng(42)

    triplet_counter = Counter()
    triplet_score_sum = Counter()

    print(f"[INFO] Bootstrap on {n_cells} cells and {n_genes} genes.")
    print(f"[INFO] n_bootstrap={n_bootstrap}, min_cells_per_gene={min_cells_per_gene}")

    for b in range(n_bootstrap):
        # Resample cells with replacement
        idx = rng.integers(0, n_cells, size=n_cells)
        sample_mat = expr_mat[idx, :]

        corr = _compute_pair_scores(sample_mat)

        # Simple threshold for edges (not explicitly used for filtering here,
        # but kept to mirror the original design)
        edge_mask = (corr >= edge_threshold) | (corr <= -edge_threshold)

        # Triplet scoring
        for i in range(n_genes):
            for j in range(n_genes):
                if i == j:
                    continue
                if not edge_mask[i, j]:
                    continue
                for k in range(n_genes):
                    if len({i, j, k}) < 3:
                        continue
                    if not edge_mask[j, k]:
                        continue

                    score = abs(corr[i, j]) * abs(corr[j, k])
                    if score >= triplet_threshold:
                        triplet = (genes[i], genes[j], genes[k])
                        triplet_counter[triplet] += 1
                        triplet_score_sum[triplet] += score

    if len(triplet_counter) == 0:
        representative_triplets = pd.DataFrame(columns=["X", "Y", "Z", "freq", "mean_score"])
        consensus_triplets = representative_triplets.copy()
        return {
            "representative_triplets": representative_triplets,
            "consensus_triplets": consensus_triplets,
        }

    # Build DataFrame of representative triplets
    total_boot = float(n_bootstrap)
    rows = []
    for (x, y, z), cnt in triplet_counter.items():
        freq = cnt / total_boot
        mean_score = triplet_score_sum[(x, y, z)] / cnt
        rows.append({"X": x, "Y": y, "Z": z, "freq": freq, "mean_score": mean_score})

    rep_df = pd.DataFrame(rows).sort_values("mean_score", ascending=False).reset_index(drop=True)

    # Consensus = freq >= 0.5 (can be adjusted by caller if needed)
    cons_df = rep_df[rep_df["freq"] >= 0.5].reset_index(drop=True)

    return {
        "representative_triplets": rep_df,
        "consensus_triplets": cons_df,
    }
