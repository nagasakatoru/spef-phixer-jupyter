# -*- coding: utf-8 -*-
"""
spef_phixer.experiment_c
========================

Experiment **C** (Reviewer #2 / #1 kernel concern): spatial-decay **kernel
sensitivity**. Run the SpeF-Phixer core on the *same* tumor-immune interface
patches under several distance-decay formulations and quantify how the choice
reshapes the inferred directed edges -- in particular whether membrane /
contact-dependent edges are diluted under the inverse-square law, as the
manuscript's Table 5 suggested.

Kernels compared (field_kernel):
    inverse_square  w = 1/(d^2+eps)     (manuscript default)
    inverse         w = 1/(d+eps)
    exp             w = exp(-d/lambda)  (lambda in microns; --kernel-param)
    gaussian        w = exp(-d^2/2sigma^2)
    none            g'_i = g_i          (no spatial aggregation; expression-only)

Outputs (under out_dir):
    kernel_edge_overlap.csv       per (kernel, patch): n_edges, n_triplets,
                                  mean phi, Jaccard vs inverse_square
    kernel_summary.csv            per kernel: pooled counts + mean Jaccard
    consensus_edges_<kernel>.csv  pooled consensus edges per kernel
    edge_category_by_kernel.csv   [only if --categories gene_categories.csv given]
                                  membrane / receptor / ... edge-category fractions
"""

from __future__ import annotations

__version__ = "1.1.0"

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from .io_spatial import load, describe
    from .patch_select import select_interface_patches, assign_cell_types, DEFAULT_PATCH_UM
    from .real_data import run_patch, DEFAULT_ANCHORS
except ImportError:
    from io_spatial import load, describe  # type: ignore
    from patch_select import select_interface_patches, assign_cell_types, DEFAULT_PATCH_UM  # type: ignore
    from real_data import run_patch, DEFAULT_ANCHORS  # type: ignore


KERNELS_DEFAULT = ["inverse_square", "inverse", "exp", "gaussian", "none"]


def _edge_set(triplets: pd.DataFrame) -> set:
    """Directed consensus edges (X->Y and Y->Z) from a triplet table."""
    edges = set()
    if triplets is None or len(triplets) == 0:
        return edges
    for _, r in triplets.iterrows():
        edges.add((str(r["X"]), str(r["Y"])))
        edges.add((str(r["Y"]), str(r["Z"])))
    return edges


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_kernel_comparison(
    raw_dir: os.PathLike,
    out_dir: os.PathLike,
    *,
    platform: Optional[str] = None,
    bin_um: int = 8,
    patch_um: float = DEFAULT_PATCH_UM,
    top_n: int = 8,
    kernels: Sequence[str] = KERNELS_DEFAULT,
    kernel_param: Optional[float] = None,
    B: int = 200,
    n_jobs: int = 1,
    min_nodes: int = 150,
    tumor_frac_min: float = 0.20,
    immune_frac_min: float = 0.10,
    categories_csv: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    load_kw = {"bin_um": bin_um} if platform == "visium_hd" else {}
    sd = load(raw_dir, platform=platform, dataset_id=dataset_id, **load_kw)
    print(describe(sd))

    labels, _ = assign_cell_types(sd)
    patches, _ = select_interface_patches(
        sd, patch_um=patch_um, labels=labels, min_nodes=min_nodes,
        tumor_frac_min=tumor_frac_min, immune_frac_min=immune_frac_min, top_n=top_n,
    )
    print("[exp_c] %d interface patches; comparing kernels: %s"
          % (len(patches), ", ".join(kernels)))

    # edges per (kernel, patch), plus pooled edge sets per kernel
    rows: List[dict] = []
    pooled_edges: Dict[str, set] = {k: set() for k in kernels}
    pooled_triplets: Dict[str, List[pd.DataFrame]] = {k: [] for k in kernels}

    for pi, p in enumerate(patches):
        ref_edges = None
        for k in kernels:
            wdir = out / ("patch_%02d_%s" % (pi, p.patch_id())) / k
            try:
                res = run_patch(sd, p, wdir, anchor_genes=DEFAULT_ANCHORS, B=B,
                                n_jobs=n_jobs, run_gam=False,
                                field_kernel=k, field_kernel_param=kernel_param)
            except Exception as e:
                print("[exp_c][ERROR] %s / %s -> %s" % (p.patch_id(), k, e))
                continue
            trip = res.get("triplets")
            edges = _edge_set(trip)
            pooled_edges[k] |= edges
            if trip is not None and len(trip) > 0:
                t = trip.copy(); t.insert(0, "patch_id", p.patch_id()); t.insert(1, "kernel", k)
                pooled_triplets[k].append(t)
            if k == "inverse_square":
                ref_edges = edges
            phi_mean = float(pd.to_numeric(trip.get("phi_XY_mean"), errors="coerce").abs().mean()) \
                if (trip is not None and len(trip) and "phi_XY_mean" in trip.columns) else float("nan")
            rows.append({
                "patch_id": p.patch_id(), "kernel": k,
                "n_triplets": 0 if trip is None else int(len(trip)),
                "n_edges": len(edges), "mean_abs_phi_XY": phi_mean,
                "jaccard_vs_invsq": (_jaccard(edges, ref_edges)
                                     if ref_edges is not None else float("nan")),
            })

    overlap = pd.DataFrame(rows)
    overlap.to_csv(out / "kernel_edge_overlap.csv", index=False)

    # pooled per-kernel summary
    summ = []
    for k in kernels:
        pooled = pd.concat(pooled_triplets[k], ignore_index=True) if pooled_triplets[k] else pd.DataFrame()
        if len(pooled):
            pooled.to_csv(out / ("consensus_triplets_%s.csv" % k), index=False)
        sub = overlap[overlap["kernel"] == k]
        summ.append({
            "kernel": k,
            "pooled_unique_edges": len(pooled_edges[k]),
            "total_triplets": int(sub["n_triplets"].sum()) if len(sub) else 0,
            "mean_jaccard_vs_invsq": float(sub["jaccard_vs_invsq"].mean()) if len(sub) else float("nan"),
            "mean_abs_phi_XY": float(sub["mean_abs_phi_XY"].mean()) if len(sub) else float("nan"),
        })
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "kernel_summary.csv", index=False)
    print("\n[exp_c] kernel summary:\n" + summary.to_string(index=False))

    # optional edge-category analysis (membrane dilution, etc.)
    if categories_csv:
        cat_df = _edge_category_table(pooled_edges, categories_csv)
        if cat_df is not None:
            cat_df.to_csv(out / "edge_category_by_kernel.csv", index=False)
            print("\n[exp_c] edge-category fractions by kernel:\n" + cat_df.to_string(index=False))

    with open(out / "exp_c_summary.json", "w", encoding="utf-8") as f:
        json.dump({"dataset_id": sd.meta["dataset_id"], "platform": sd.meta["platform"],
                   "n_patches": len(patches), "kernels": list(kernels)},
                  f, indent=2, ensure_ascii=False)
    return summary


def _edge_category_table(pooled_edges: Dict[str, set], categories_csv: str) -> Optional[pd.DataFrame]:
    """
    Given a gene->category map (CSV with columns gene,category), compute the
    fraction of consensus edges in each category-pair per kernel, plus a
    'membrane_associated' aggregate. This directly tests whether membrane /
    contact-dependent edges are diluted under a given kernel.
    """
    try:
        cmap = pd.read_csv(categories_csv)
    except Exception as e:
        print("[exp_c][WARN] could not read categories csv: %s" % e)
        return None
    if not {"gene", "category"}.issubset(cmap.columns):
        print("[exp_c][WARN] categories csv needs columns gene,category")
        return None
    g2c = {str(r["gene"]).upper(): str(r["category"]) for _, r in cmap.iterrows()}
    membrane_like = {"membrane", "receptor", "ligand"}

    rows = []
    for k, edges in pooled_edges.items():
        if not edges:
            continue
        n = len(edges)
        cat_pair_counts: Dict[str, int] = {}
        membrane_hits = 0
        for (a, b) in edges:
            ca = g2c.get(a.upper(), "unknown")
            cb = g2c.get(b.upper(), "unknown")
            key = "%s->%s" % (ca, cb)
            cat_pair_counts[key] = cat_pair_counts.get(key, 0) + 1
            if ca in membrane_like or cb in membrane_like:
                membrane_hits += 1
        row = {"kernel": k, "n_edges": n,
               "membrane_associated_frac": membrane_hits / n}
        # top category pairs as fractions
        for key, c in sorted(cat_pair_counts.items(), key=lambda kv: -kv[1])[:8]:
            row["frac_%s" % key] = c / n
        rows.append(row)
    return pd.DataFrame(rows) if rows else None


def _main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Experiment C: spatial-decay kernel sensitivity.")
    p.add_argument("--path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--platform", choices=["xenium", "visium_hd"], default=None)
    p.add_argument("--bin-um", type=int, default=8)
    p.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM)
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--kernels", nargs="+", default=KERNELS_DEFAULT)
    p.add_argument("--kernel-param", type=float, default=None,
                   help="lambda (exp) or sigma (gaussian) in microns; default 20")
    p.add_argument("--B", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--categories", default=None,
                   help="optional gene,category CSV for membrane edge-category analysis")
    p.add_argument("--dataset-id", default=None)
    args = p.parse_args(argv)
    run_kernel_comparison(
        args.path, args.out, platform=args.platform, bin_um=args.bin_um,
        patch_um=args.patch_um, top_n=args.top_n, kernels=args.kernels,
        kernel_param=args.kernel_param, B=args.B, n_jobs=args.n_jobs,
        categories_csv=args.categories, dataset_id=args.dataset_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
