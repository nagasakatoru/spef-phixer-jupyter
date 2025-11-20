from typing import Tuple
import numpy as np
import pandas as pd


def _infer_cell_type_column(scrna_df: pd.DataFrame) -> str:
    """Infer the column in the scRNA table that corresponds to cell type.

    We keep this intentionally simple and conservative.
    """
    candidates = ["cell_type", "label", "cluster", "ai_label"]
    for c in candidates:
        if c in scrna_df.columns:
            return c
    raise ValueError(
        "Could not infer cell-type column in scRNA table. "
        "Expected one of: 'cell_type', 'label', 'cluster', 'ai_label'."
    )


def _infer_gene_expression_columns(scrna_df: pd.DataFrame) -> Tuple[str, str]:
    """Infer the (gene, expression) column names from the scRNA table.

    We assume a long-format table with columns like:
    - gene / feature / marker
    - expression / expr / value
    """
    gene_candidates = ["gene", "feature", "marker"]
    expr_candidates = ["expression", "expr", "value", "count"]

    gene_col = None
    expr_col = None

    for c in gene_candidates:
        if c in scrna_df.columns:
            gene_col = c
            break

    for c in expr_candidates:
        if c in scrna_df.columns:
            expr_col = c
            break

    if gene_col is None or expr_col is None:
        raise ValueError(
            "Could not infer gene/expression columns in scRNA table. "
            "Expected some of: gene/feature/marker and expression/expr/value/count."
        )

    return gene_col, expr_col


def map_expression_to_cells(
    annotation_df: pd.DataFrame,
    scrna_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """Map scRNA expression profiles to AI-detected cells.

    This function performs a very simple, generic mapping:

    - `annotation_df` contains AI-derived cells with at least:
      ['x', 'y', 'pred', 'prob']
    - `scrna_df` contains scRNA expression in long format:
      [cell_type, gene, expression] (column names inferred)

    For each AI cell with predicted label `pred`, we:
    - find all scRNA rows where cell_type == pred
    - for each gene, sample one expression value from those rows
    - return a long-format table of mapped expression:

        columns:
            cell_index  (int)
            x, y, pred, prob
            gene, expression

    This is intentionally simple and is meant as a demonstration.
    You can replace this function with your own Cu-Cyto-based
    mapping logic or a more advanced matching strategy.
    """
    rng = np.random.default_rng(random_state)

    if not {"x", "y", "pred"}.issubset(annotation_df.columns):
        raise ValueError("annotation_df must contain at least 'x', 'y', and 'pred' columns.")

    # Optional: allow prob/color to be missing
    if "prob" not in annotation_df.columns:
        annotation_df = annotation_df.copy()
        annotation_df["prob"] = 1.0

    cell_type_col = _infer_cell_type_column(scrna_df)
    gene_col, expr_col = _infer_gene_expression_columns(scrna_df)

    # Group scRNA by (cell_type, gene) for sampling
    grouped = scrna_df.groupby([cell_type_col, gene_col])[expr_col]

    mapped_rows = []
    for cell_idx, row in annotation_df.reset_index(drop=True).iterrows():
        cell_type = row["pred"]
        # Get expression distribution for this predicted cell type
        try:
            sub = grouped.get_group((cell_type, slice(None)))
        except Exception:
            # No expression profiles for this cell type → skip
            continue

        # sub is a Series with a MultiIndex; we re-index into a DataFrame
        sub_df = sub.reset_index()
        # Each row: [cell_type_col, gene_col, expr_col]
        genes = sub_df[gene_col].unique()

        for g in genes:
            gvals = sub_df.loc[sub_df[gene_col] == g, expr_col].values
            if len(gvals) == 0:
                continue
            expr = rng.choice(gvals)
            mapped_rows.append({
                "cell_index": cell_idx,
                "x": row["x"],
                "y": row["y"],
                "pred": row["pred"],
                "prob": row["prob"],
                "gene": g,
                "expression": float(expr),
            })

    mapped_long = pd.DataFrame(mapped_rows)
    return mapped_long
