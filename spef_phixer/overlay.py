from typing import Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _merge_expression_for_triplet(
    anno_df: pd.DataFrame,
    mapped_long: pd.DataFrame,
    triplet: tuple,
) -> Optional[pd.DataFrame]:
    """Merge annotation and mapped expression for a single triplet.

    Returns a DataFrame with columns:
        x, y, pred, prob, gene, expression
    filtered to the three genes in the triplet.
    """
    X, Y, Z = triplet
    genes = [X, Y, Z]

    sub_expr = mapped_long[mapped_long["gene"].isin(genes)].copy()
    if sub_expr.empty:
        return None

    # bring x,y,prob,pred if available
    meta_cols = ["cell_index", "x", "y", "pred", "prob"]
    meta_cols = [c for c in meta_cols if c in sub_expr.columns]

    if "cell_index" not in sub_expr.columns:
        # cannot merge reliably
        return None

    expr = sub_expr[meta_cols + ["gene", "expression"]].copy()
    return expr


def _plot_triplet_overlay(
    df: pd.DataFrame,
    triplet: tuple,
    mode: str,
    out_path: Path,
) -> None:
    """Create a simple overlay plot for one triplet and mode.

    - Cells are plotted by (x, y).
    - Color encodes which gene is dominant in expression for that cell.
    - The title shows the triplet and the inferred mode.
    """
    X, Y, Z = triplet

    pivot = df.pivot_table(
        index=["cell_index", "x", "y"],
        columns="gene",
        values="expression",
        aggfunc="mean",
    ).reset_index()

    # determine dominant gene
    genes = [g for g in [X, Y, Z] if g in pivot.columns]
    if len(genes) < 3:
        return

    vals = pivot[genes].values
    max_idx = np.argmax(vals, axis=1)
    colors = np.array(["red", "green", "blue"])
    point_colors = colors[max_idx]

    plt.figure(figsize=(4, 4))
    plt.scatter(pivot["x"], pivot["y"], c=point_colors, s=5, alpha=0.7, edgecolors="none")
    plt.gca().invert_yaxis()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{X} → {Y} → {Z} ({mode})")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def generate_overlays(
    anno_df: pd.DataFrame,
    mapped_long: pd.DataFrame,
    gam_results: pd.DataFrame,
    out_dir: Path,
    max_triplets_per_mode: int = 30,
) -> None:
    """Generate overlays for converged / mediated triplets only.

    Parameters
    ----------
    anno_df : DataFrame
        Original AI-detected cell table.
    mapped_long : DataFrame
        Long-format expression table (output of `map_expression_to_cells`).
    gam_results : DataFrame
        Output of `run_gam_for_triplets`.
    out_dir : Path
        Base directory for output PNG files.
    max_triplets_per_mode : int
        Maximum number of triplets to visualize per mode ("converged", "mediated").

    Notes
    -----
    - No null overlays are generated.
    - Only `mode` in {"converged", "mediated"} are visualized.
    """
    out_dir = Path(out_dir)
    plot_dir = out_dir / "overlays"
    plot_dir.mkdir(parents=True, exist_ok=True)

    if gam_results.empty:
        print("[WARN] No GAM results provided; skipping overlay generation.")
        return

    for mode in ["converged", "mediated"]:
        df_mode = gam_results[gam_results["mode"] == mode].head(max_triplets_per_mode)
        if df_mode.empty:
            continue

        for _, row in df_mode.iterrows():
            triplet = (row["X"], row["Y"], row["Z"])
            merged = _merge_expression_for_triplet(anno_df, mapped_long, triplet)
            if merged is None or merged.empty:
                continue

            fname = f"{mode}_{row['X']}_{row['Y']}_{row['Z']}.png"
            out_path = plot_dir / fname
            _plot_triplet_overlay(merged, triplet, mode, out_path)

    print(f"[INFO] Overlays saved to: {plot_dir}")
