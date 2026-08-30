# -*- coding: utf-8 -*-
"""
spef_phixer.experiment_d
========================

Experiment **D** (Xenium only): use Xenium's molecule-level cell assignment
(``transcripts.parquet`` ``cell_id``) to isolate what an AI cell-type mapping
step removes, on real data, with the measured single-cell co-occurrence as the
reference.

Because every Xenium transcript carries a confirmed ``cell_id``, the true set of
genes co-detected **within the same cell** is known. We compare four inputs to
the SpeF-Phixer downstream (fields -> phi-mixing -> triplets -> GAM -> PDR),
all on the SAME cells and coordinates:

    real     measured per-cell expression (within-cell co-occurrence intact) -- REFERENCE
    shuffle  within-subtype random permutation of whole cell vectors
             (marginal distributions kept; within-cell co-occurrence destroyed)
    typemean (a) each cell replaced by its subtype MEAN profile
             (averaging: loses cell-to-cell variability and co-occurrence)
    onehot   (b) each cell reduced to a SINGLE transcript (one gene kept)
             (information reduction: co-occurrence unobservable per cell)

Condition (a)/(typemean) is the closest analogue of the AI mapping (assign a
type, hand the cell that type's representative profile). Conditions shuffle and
onehot bracket the two mechanisms (co-occurrence destruction; information loss).

Evaluation is relative to `real`: edge Jaccard, direction agreement, mediated/
convergent class agreement, and PDR per condition. No ground-truth GRN is
assumed; `real` is the reference that keeps the measured within-cell signal.

Not applicable to Visium HD: bin matrices carry no per-molecule cell assignment,
so the within-cell co-occurrence reference cannot be defined.
"""

from __future__ import annotations

__version__ = "1.1.1"

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    from .io_spatial import SpatialData, normalize_log1p, harmonize_genes
    from .patch_select import (select_interface_patches, assign_cell_types,
                               DEFAULT_PATCH_UM)
    from .real_data import run_patch, DEFAULT_ANCHORS, compute_pdr
    import dataclasses
except ImportError:
    from io_spatial import SpatialData, normalize_log1p, harmonize_genes  # type: ignore
    from patch_select import (select_interface_patches, assign_cell_types,  # type: ignore
                              DEFAULT_PATCH_UM)
    from real_data import run_patch, DEFAULT_ANCHORS, compute_pdr  # type: ignore
    import dataclasses

CONTROL_PREFIXES = ("NegControlProbe", "NegControlCodeword", "BLANK", "antisense",
                    "UnassignedCodeword", "DeprecatedCodeword", "Intergenic")


# --------------------------------------------------------------------------- #
# 1) aggregate transcripts.parquet -> per-cell counts (within-cell co-occurrence)
# --------------------------------------------------------------------------- #
def load_xenium_cells_from_transcripts(
    raw_dir: os.PathLike, *, qv_min: float = 20.0, dataset_id: Optional[str] = None,
    columns: Sequence[str] = ("cell_id", "feature_name", "qv"),
) -> Tuple[SpatialData, pd.DataFrame]:
    """
    Build a per-cell SpatialData from transcripts.parquet, keeping only assigned,
    quality-filtered, non-control transcripts. Also returns the raw long table of
    (cell_id, gene) kept (needed to build the 'onehot' condition faithfully).
    Coordinates come from cells.parquet centroids.
    """
    raw = Path(raw_dir)
    tp = raw / "transcripts.parquet"
    if not tp.exists():
        raise FileNotFoundError("experiment D needs %s" % tp)
    tx = pd.read_parquet(tp, columns=list(columns))
    tx["cell_id"] = tx["cell_id"].astype(str)
    tx = tx[tx["cell_id"] != "UNASSIGNED"]
    if "qv" in tx.columns:
        tx = tx[tx["qv"] >= qv_min]
    tx["feature_name"] = tx["feature_name"].astype(str)
    mask_ctrl = tx["feature_name"].str.startswith(CONTROL_PREFIXES)
    tx = tx[~mask_ctrl]
    if len(tx) == 0:
        raise ValueError("no transcripts left after filtering")

    genes = sorted(tx["feature_name"].unique())
    gidx = {g: i for i, g in enumerate(genes)}
    cells = sorted(tx["cell_id"].unique())
    cidx = {c: i for i, c in enumerate(cells)}

    rows = tx["cell_id"].map(cidx).to_numpy()
    cols = tx["feature_name"].map(gidx).to_numpy()
    data = np.ones(len(tx), dtype=np.float32)
    counts = sp.csr_matrix((data, (rows, cols)), shape=(len(cells), len(genes)))
    counts.sum_duplicates()

    # coordinates from cells.parquet
    cp = pd.read_parquet(raw / "cells.parquet")
    cp["cell_id"] = cp["cell_id"].astype(str)
    cp = cp.set_index("cell_id")
    common = [c for c in cells if c in cp.index]
    keep = np.array([cidx[c] for c in common])
    counts = counts[keep]
    coords = cp.loc[common, ["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
    cells = common

    counts, genes = harmonize_genes(counts, genes)
    norm = normalize_log1p(counts)
    meta = {"platform": "xenium", "dataset_id": dataset_id or raw.parent.name,
            "n_nodes": counts.shape[0], "n_genes": counts.shape[1], "source": "transcripts"}
    sd = SpatialData(coords, norm, genes, cells, meta, raw_counts=counts)
    # long table (kept transcripts) for the onehot condition
    long_kept = tx[["cell_id", "feature_name"]].copy()
    long_kept = long_kept[long_kept["cell_id"].isin(set(cells))]
    return sd, long_kept


# --------------------------------------------------------------------------- #
# 2) the four conditions (all share coords + gene order of `real`)
# --------------------------------------------------------------------------- #
def _sd_like(sd: SpatialData, counts: sp.csr_matrix, tag: str) -> SpatialData:
    norm = normalize_log1p(counts.tocsr())
    meta = dict(sd.meta); meta["condition"] = tag
    return SpatialData(sd.coords.copy(), norm, list(sd.genes), list(sd.barcodes),
                       meta, raw_counts=counts.tocsr())


def make_conditions(
    sd_real: SpatialData, labels: np.ndarray, long_kept: Optional[pd.DataFrame],
    seed: int = 0,
) -> Dict[str, SpatialData]:
    """
    Return the expression-based conditions (raw counts), all on real coordinates:
      real, expr_shuffle_within_subtype, typemean, onehot.

    The coord_shuffle_global condition is NOT built here: it keeps real
    expression and permutes coordinates *within each patch* after patch
    selection (see run_experiment_d), so that interface-patch selection (done on
    real coordinates) is identical across all conditions.
    """
    rng = np.random.default_rng(seed)
    C = sd_real.raw_counts.tocsr().astype(np.float32)
    N, G = C.shape
    types = np.asarray(labels)
    out: Dict[str, SpatialData] = {"real": sd_real}

    # --- expr_shuffle_within_subtype: permute whole cell vectors within subtype
    #     (marginals kept; cell expression<->coordinate correspondence broken).
    #     Closest analogue of the AI mapping's probabilistic type assignment. ---
    perm = np.arange(N)
    for t in np.unique(types):
        idx = np.where(types == t)[0]
        perm[idx] = rng.permutation(idx)
    out["expr_shuffle_within_subtype"] = _sd_like(sd_real, C[perm], "expr_shuffle_within_subtype")

    # --- typemean: each cell -> its subtype MEAN profile (AI-mapping averaging) ---
    mean_rows = np.zeros((N, G), dtype=np.float32)
    for t in np.unique(types):
        idx = np.where(types == t)[0]
        mu = np.asarray(C[idx].mean(axis=0)).ravel()
        mean_rows[idx] = mu
    out["typemean"] = _sd_like(sd_real, sp.csr_matrix(mean_rows), "typemean")

    # --- onehot: keep exactly one transcript (gene) per cell (info-loss floor) ---
    onehot = _build_onehot(sd_real, C, long_kept, rng)
    out["onehot"] = _sd_like(sd_real, onehot, "onehot")
    return out


# order used for output tables / summaries
CONDITION_ORDER = ["real", "coord_shuffle_global", "expr_shuffle_within_subtype",
                   "typemean", "onehot"]
DEFAULT_CONDITIONS = tuple(CONDITION_ORDER)


def _coord_shuffle_patch(sd_patch: SpatialData, rng) -> SpatialData:
    """Real expression, coordinates permuted within the patch (global, no subtype
    constraint) -- isolates the contribution of spatial arrangement / cell-cell
    distances."""
    n = sd_patch.n_nodes
    perm = rng.permutation(n)
    meta = dict(sd_patch.meta); meta["condition"] = "coord_shuffle_global"
    return SpatialData(sd_patch.coords[perm].copy(), sd_patch.expr.tocsr(),
                       list(sd_patch.genes), list(sd_patch.barcodes), meta,
                       raw_counts=sd_patch.raw_counts)


def _build_onehot(sd_real, C, long_kept, rng) -> sp.csr_matrix:
    """One transcript per cell. If the kept long table is available, sample a
    real transcript for each cell (respecting its own molecule composition);
    otherwise sample a gene from the cell's own nonzero counts."""
    N, G = C.shape
    rows = np.arange(N)
    cols = np.zeros(N, dtype=np.int64)
    if long_kept is not None and len(long_kept):
        gidx = sd_real.gene_index()
        # one random kept transcript per cell
        pick = (long_kept.sample(frac=1.0, random_state=0)
                .drop_duplicates("cell_id", keep="first"))
        cid_to_gene = dict(zip(pick["cell_id"], pick["feature_name"]))
        for i, cid in enumerate(sd_real.barcodes):
            g = cid_to_gene.get(cid)
            cols[i] = gidx.get(str(g).upper(), 0) if g is not None else 0
    else:
        Ccsr = C.tocsr()
        for i in range(N):
            s, e = Ccsr.indptr[i], Ccsr.indptr[i + 1]
            if e > s:
                cols[i] = Ccsr.indices[rng.integers(s, e)]
    data = np.ones(N, dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(N, G))


# --------------------------------------------------------------------------- #
# 3) evaluation vs real
# --------------------------------------------------------------------------- #
def _edges_dirs(trip: Optional[pd.DataFrame]) -> Tuple[set, Dict[tuple, str]]:
    edges, dirs = set(), {}
    if trip is None or len(trip) == 0:
        return edges, dirs
    for _, r in trip.iterrows():
        for a, b, dcol in ((r["X"], r["Y"], "dir_XY_consensus"),
                           (r["Y"], r["Z"], "dir_YZ_consensus")):
            e = (str(a), str(b)); edges.add(e)
            if dcol in trip.columns:
                dirs[e] = str(r.get(dcol, ""))
    return edges, dirs


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_experiment_d(
    raw_dir: os.PathLike, out_dir: os.PathLike, *,
    patch_um: float = DEFAULT_PATCH_UM, top_n: int = 8, B: int = 200, n_jobs: int = 1,
    min_nodes: int = 150, tumor_frac_min: float = 0.20, immune_frac_min: float = 0.10,
    qv_min: float = 20.0, conditions: Sequence[str] = DEFAULT_CONDITIONS,
    seed: int = 0, dataset_id: Optional[str] = None, run_pdr: bool = True,
    run_gam: bool = True,
) -> pd.DataFrame:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    print("[exp_d] aggregating transcripts.parquet (cell_id, qv>=%.0f, controls dropped)..." % qv_min)
    sd_real, long_kept = load_xenium_cells_from_transcripts(
        raw_dir, qv_min=qv_min, dataset_id=dataset_id)
    print("[exp_d] cells=%d genes=%d" % (sd_real.n_nodes, sd_real.n_genes))

    labels, _ = assign_cell_types(sd_real)
    expr_conds = make_conditions(sd_real, labels, long_kept, seed=seed)
    want = list(conditions)
    # expression-based conditions requested (coord_shuffle handled per-patch)
    conds = {k: v for k, v in expr_conds.items() if k in want}
    do_coord_shuffle = "coord_shuffle_global" in want
    coord_rng = np.random.default_rng(seed + 777)

    # patches selected ONCE on real; identical cells/coords across conditions
    patches, _ = select_interface_patches(
        sd_real, patch_um=patch_um, labels=labels, min_nodes=min_nodes,
        tumor_frac_min=tumor_frac_min, immune_frac_min=immune_frac_min, top_n=top_n)
    n_cond = len(conds) + (1 if do_coord_shuffle else 0)
    print("[exp_d] %d interface patches x %d conditions" % (len(patches), n_cond))

    rows: List[dict] = []
    for pi, p in enumerate(patches):
        pl = dataclasses.replace(p, node_idx=np.arange(len(p.node_idx)))
        # slice each condition to this patch's cells
        ref_edges = ref_dirs = ref_gam = None
        per_cond = {}
        for cname, sdc in conds.items():
            sd_p = _slice(sdc, p.node_idx)
            res = run_patch(sd_p, pl, tempfile.mkdtemp(), anchor_genes=DEFAULT_ANCHORS,
                            B=B, n_jobs=n_jobs, run_gam=run_gam, pdr=(run_pdr and run_gam))
            per_cond[cname] = res
            if cname == "real":
                ref_edges, ref_dirs = _edges_dirs(res.get("triplets"))
                ref_gam = res.get("gam")

        # coord_shuffle_global: real expression, coordinates permuted within THIS
        # patch (built here so all conditions share identical cells/patches)
        if do_coord_shuffle:
            sd_p_real = _slice(expr_conds["real"], p.node_idx)
            sd_p_cs = _coord_shuffle_patch(sd_p_real, coord_rng)
            res_cs = run_patch(sd_p_cs, pl, tempfile.mkdtemp(), anchor_genes=DEFAULT_ANCHORS,
                               B=B, n_jobs=n_jobs, run_gam=run_gam, pdr=(run_pdr and run_gam))
            per_cond["coord_shuffle_global"] = res_cs

        for cname, res in per_cond.items():
            edges, dirs = _edges_dirs(res.get("triplets"))
            jac = _jaccard(edges, ref_edges) if ref_edges is not None else float("nan")
            # direction agreement on shared edges
            shared = (edges & ref_edges) if ref_edges else set()
            dir_ok = np.mean([dirs.get(e) == ref_dirs.get(e) for e in shared]) if shared else float("nan")
            row = {"patch_id": p.patch_id(), "condition": cname,
                   "n_triplets": 0 if res.get("triplets") is None else int(len(res["triplets"])),
                   "n_edges": len(edges),
                   "edge_jaccard_vs_real": jac,
                   "edge_recall_of_real": (len(edges & ref_edges) / len(ref_edges))
                                          if ref_edges else float("nan"),
                   "direction_agreement": dir_ok}
            pdr_tab = res.get("pdr_table")
            if pdr_tab is not None and len(pdr_tab):
                for _, pr in pdr_tab.iterrows():
                    row["pdr_%s_real" % pr["mode"]] = pr["real_pdr"]
                    row["pdr_%s_null" % pr["mode"]] = pr["null_pdr"]
            rows.append(row)
        print("[exp_d] patch %d/%d %s done" % (pi + 1, len(patches), p.patch_id()))

    df = pd.DataFrame(rows)
    df.to_csv(out / "condition_comparison_by_patch.csv", index=False)
    summ = (df.groupby("condition")
              .agg(edge_jaccard_vs_real=("edge_jaccard_vs_real", "median"),
                   edge_recall_of_real=("edge_recall_of_real", "median"),
                   direction_agreement=("direction_agreement", "median"),
                   n_triplets=("n_triplets", "median"))
              .reset_index())
    # keep a natural condition order
    order = {c: i for i, c in enumerate(CONDITION_ORDER)}
    summ["__o"] = summ["condition"].map(order).fillna(99)
    summ = summ.sort_values("__o").drop(columns="__o")
    summ.to_csv(out / "condition_summary.csv", index=False)
    with open(out / "exp_d_summary.json", "w", encoding="utf-8") as f:
        json.dump({"dataset_id": sd_real.meta["dataset_id"], "n_patches": len(patches),
                   "n_cells": sd_real.n_nodes, "n_genes": sd_real.n_genes,
                   "conditions": list(conds.keys())}, f, indent=2, ensure_ascii=False)
    print("\n[exp_d] condition summary (median across patches, vs real):\n"
          + summ.to_string(index=False))
    return summ


def _slice(sd: SpatialData, idx: np.ndarray) -> SpatialData:
    meta = dict(sd.meta)
    return SpatialData(sd.coords[idx].copy(), sd.expr[idx].tocsr(), list(sd.genes),
                       [sd.barcodes[i] for i in idx], meta,
                       raw_counts=(sd.raw_counts[idx].tocsr() if sd.raw_counts is not None else None))


def _main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Experiment D: isolate AI-mapping degradation via Xenium cell_id (Xenium only).")
    p.add_argument("--path", required=True, help="Xenium raw dir with transcripts.parquet")
    p.add_argument("--out", required=True)
    p.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM)
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--B", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--qv-min", type=float, default=20.0)
    p.add_argument("--no-pdr", action="store_true")
    p.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    p.add_argument("--dataset-id", default=None)
    args = p.parse_args(argv)
    run_experiment_d(args.path, args.out, patch_um=args.patch_um, top_n=args.top_n,
                     B=args.B, n_jobs=args.n_jobs, qv_min=args.qv_min,
                     conditions=args.conditions, run_pdr=not args.no_pdr,
                     dataset_id=args.dataset_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
