from typing import Optional
import numpy as np
import pandas as pd
from pygam import LinearGAM, s
from pathlib import Path


def _prepare_triplet_data(
    mapped_long: pd.DataFrame,
    triplet: tuple,
) -> Optional[pd.DataFrame]:
    """Extract a wide-format DataFrame for a single gene triplet.

    Returns a frame with columns:
        X, Y, Z, prob, pred
    or None if there are not enough cells.
    """
    X, Y, Z = triplet

    sub = mapped_long[mapped_long["gene"].isin([X, Y, Z])].copy()
    if sub.empty:
        return None

    wide = sub.pivot_table(
        index="cell_index",
        columns="gene",
        values="expression",
        aggfunc="mean",
    )

    # Require all three genes to be present
    for g in [X, Y, Z]:
        if g not in wide.columns:
            return None

    out = wide[[X, Y, Z]].rename(columns={X: "X", Y: "Y", Z: "Z"}).copy()

    # prob/pred are optional; we simply attach if available
    meta_cols = []
    for c in ["prob", "pred"]:
        if c in sub.columns:
            meta_cols.append(c)

    if meta_cols:
        meta = sub.drop_duplicates("cell_index")[["cell_index"] + meta_cols].set_index("cell_index")
        out = out.join(meta, how="left")

    out = out.dropna(subset=["X", "Y", "Z"])
    if len(out) < 20:
        return None

    return out.reset_index(drop=False)


def run_gam_for_triplets(
    mapped_long: pd.DataFrame,
    consensus_triplets: pd.DataFrame,
    spline_basis: int = 10,
    work_dir: Path = None,
) -> pd.DataFrame:
    """Run a simple GAM-based mediation / convergence analysis.

    For each triplet (X, Y, Z), we fit two GAMs:

    1. Convergence model:
           Y ~ s(X) + s(Z)
    2. Mediation model:
           Z ~ s(X) + s(Y)

    We then compare the deviance explained by each model and assign
    a coarse label:

    - mode = "converged" if convergence explains more
    - mode = "mediated"  if mediation explains more
    - mode = "uncertain" otherwise

    This is a lightweight analogue of the more sophisticated
    mediation / convergence analysis in the full SpeF-Phixer.
    """
    results = []

    if work_dir is not None:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    for _, row in consensus_triplets.iterrows():
        triplet = (row["X"], row["Y"], row["Z"])
        df_triplet = _prepare_triplet_data(mapped_long, triplet)
        if df_triplet is None:
            continue

        # Convergence: Y ~ s(X) + s(Z)
        X_conv = df_triplet[["X", "Z"]].values
        y_conv = df_triplet["Y"].values

        gam_conv = LinearGAM(s(0, n_splines=spline_basis) + s(1, n_splines=spline_basis))
        gam_conv.fit(X_conv, y_conv)
        dev_conv = gam_conv.deviance_exp_

        # Mediation: Z ~ s(X) + s(Y)
        X_med = df_triplet[["X", "Y"]].values
        y_med = df_triplet["Z"].values

        gam_med = LinearGAM(s(0, n_splines=spline_basis) + s(1, n_splines=spline_basis))
        gam_med.fit(X_med, y_med)
        dev_med = gam_med.deviance_exp_

        if dev_conv > dev_med + 0.05:
            mode = "converged"
        elif dev_med > dev_conv + 0.05:
            mode = "mediated"
        else:
            mode = "uncertain"

        results.append({
            "X": triplet[0],
            "Y": triplet[1],
            "Z": triplet[2],
            "deviance_converged": float(dev_conv),
            "deviance_mediated": float(dev_med),
            "mode": mode,
            "n_cells": int(len(df_triplet)),
        })

    if not results:
        return pd.DataFrame(columns=[
            "X", "Y", "Z", "deviance_converged", "deviance_mediated", "mode", "n_cells"
        ])

    out_df = pd.DataFrame(results).sort_values(
        ["mode", "deviance_converged", "deviance_mediated"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    if work_dir is not None:
        out_df.to_csv(work_dir / "gam_results.csv", index=False)

    return out_df
