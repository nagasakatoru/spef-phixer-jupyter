# -*- coding: utf-8 -*-
"""
spef_phixer.patch_select
=========================

Tile a large spatial dataset (Xenium / Visium HD, loaded via
:mod:`spef_phixer.io_spatial`) into fixed micron-square patches and select the
ones that sit at a **tumor-immune interface**, i.e. tiles where tumor/epithelial
nodes and immune nodes co-occur. These are the biologically meaningful regions
the SpeF-Phixer manuscript analyses (CD103+/CD8+ immune cells adjacent to tumor
nests), reproduced here on public data without any AI cell classification --
cell types are approximated directly from marker expression.

Pipeline
--------
1. marker-based cell-type proxy   -> per-node label (tumor / cd8t / trm / bcell /
                                     myeloid / stroma / endo / unassigned)
2. grid tiling at `patch_um`       -> (ix, iy) tile per node
3. per-tile composition            -> n_nodes, tumor_frac, immune_frac, ...
4. filter + rank                   -> top interface patches

The default patch size is 146.766 um (the manuscript's 802 px x 0.183 um/px),
overridable because public-platform densities differ from the augmented WSI.

Only numpy/pandas are required here; matplotlib is optional (QC scatter).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from .io_spatial import SpatialData
except Exception:  # allow running as a script
    from io_spatial import SpatialData  # type: ignore


# manuscript patch size: 802 px * 0.183 um/px
DEFAULT_PATCH_UM = 146.766

# --------------------------------------------------------------------------- #
# marker panels (CRC). Only markers present in the dataset are used; the rest
# are silently skipped so the same panel works across Xenium/Visium HD.
# --------------------------------------------------------------------------- #
DEFAULT_PANELS: Dict[str, List[str]] = {
    "tumor":   ["EPCAM", "KRT8", "KRT18", "KRT19", "CDX2", "CEACAM5", "CEACAM6", "ELF3"],
    "cd8t":    ["CD8A", "CD8B", "GZMB", "GZMK", "NKG7", "CD3D", "CD3E"],
    "trm":     ["ITGAE", "CD69", "ITGA1"],
    "bcell":   ["MS4A1", "CD79A", "CD79B", "MZB1"],
    "myeloid": ["CD68", "CD14", "LYZ", "ITGAX", "CD163", "C1QA", "C1QB"],
    "stroma":  ["COL1A1", "COL1A2", "PDGFRB", "PDGFRA", "DCN", "ACTA2", "LUM"],
    "endo":    ["PECAM1", "VWF", "CLDN5", "CDH5"],
}

# which proxy types count as "immune" for interface scoring
IMMUNE_TYPES = ("cd8t", "trm", "bcell", "myeloid")
TUMOR_TYPES = ("tumor",)


@dataclass
class PatchSpec:
    dataset_id: str
    ix: int
    iy: int
    x0: float
    y0: float
    x1: float
    y1: float
    node_idx: np.ndarray          # indices into the parent SpatialData
    n_nodes: int
    tumor_frac: float
    immune_frac: float
    type_fracs: Dict[str, float] = field(default_factory=dict)
    interface_score: float = 0.0

    def patch_id(self) -> str:
        return "%s_x%03d_y%03d" % (self.dataset_id, self.ix, self.iy)


# --------------------------------------------------------------------------- #
# 1) marker-based cell-type proxy
# --------------------------------------------------------------------------- #
def _zscore_columns(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (mat - mu) / sd


def assign_cell_types(
    sd: SpatialData,
    panels: Optional[Dict[str, List[str]]] = None,
    min_score: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, List[str]]]:
    """
    Assign each node to the argmax cell-type proxy.

    Each type score is the mean per-gene z-scored expression over that type's
    markers present in the dataset. Nodes whose best score <= `min_score` are
    labelled 'unassigned'.

    Returns (labels[str array], used_panels) where used_panels lists the markers
    actually found per type.
    """
    panels = panels or DEFAULT_PANELS
    gidx = sd.gene_index()
    used: Dict[str, List[str]] = {}
    type_names: List[str] = []
    score_cols: List[np.ndarray] = []

    # densify only the union of marker columns (small), not the whole matrix
    needed = sorted({g.upper() for gs in panels.values() for g in gs if g.upper() in gidx})
    if not needed:
        raise ValueError("none of the panel markers are present in this dataset")
    col_pos = [gidx[g] for g in needed]
    sub = np.asarray(sd.expr[:, col_pos].todense(), dtype=np.float32)
    subz = _zscore_columns(sub)
    pos_of = {g: k for k, g in enumerate(needed)}

    for t, genes in panels.items():
        present = [g.upper() for g in genes if g.upper() in pos_of]
        if not present:
            continue
        used[t] = present
        cols = [pos_of[g] for g in present]
        score_cols.append(subz[:, cols].mean(axis=1))
        type_names.append(t)

    S = np.column_stack(score_cols)             # (N, T)
    best = S.argmax(axis=1)
    best_score = S[np.arange(S.shape[0]), best]
    labels = np.array([type_names[b] for b in best], dtype=object)
    labels[best_score <= min_score] = "unassigned"
    return labels, used


# --------------------------------------------------------------------------- #
# 2-4) tiling + interface selection
# --------------------------------------------------------------------------- #
def select_interface_patches(
    sd: SpatialData,
    *,
    patch_um: float = DEFAULT_PATCH_UM,
    labels: Optional[np.ndarray] = None,
    panels: Optional[Dict[str, List[str]]] = None,
    min_nodes: int = 150,
    tumor_frac_min: float = 0.20,
    immune_frac_min: float = 0.10,
    top_n: Optional[int] = 10,
    rank_by: str = "interface",       # 'interface' | 'immune' | 'nodes'
) -> Tuple[List[PatchSpec], pd.DataFrame]:
    """
    Tile `sd` into `patch_um`-square patches and return interface patches.

    A tile qualifies when it has >= `min_nodes`, tumor fraction >= `tumor_frac_min`
    and immune fraction >= `immune_frac_min`. Ranking:
      interface : balance*abundance = 2*min(tumor,immune)/(tumor+immune) *
                  (tumor_frac+immune_frac) * log1p(n_nodes)   [default]
      immune    : immune_frac then n_nodes
      nodes     : n_nodes

    Returns (patches, tiles_dataframe). The dataframe has every non-empty tile
    with its composition, useful for QC/thresholding.
    """
    if labels is None:
        labels, _ = assign_cell_types(sd, panels=panels)

    x = sd.coords[:, 0]
    y = sd.coords[:, 1]
    x0g, y0g = float(x.min()), float(y.min())
    ix = np.floor((x - x0g) / patch_um).astype(np.int64)
    iy = np.floor((y - y0g) / patch_um).astype(np.int64)

    is_tumor = np.isin(labels, TUMOR_TYPES)
    is_immune = np.isin(labels, IMMUNE_TYPES)

    df = pd.DataFrame({
        "ix": ix, "iy": iy, "node": np.arange(sd.n_nodes),
        "label": labels, "tumor": is_tumor, "immune": is_immune,
    })
    grp = df.groupby(["ix", "iy"], sort=True)

    rows = []
    patches: List[PatchSpec] = []
    ds_id = str(sd.meta.get("dataset_id", "dataset"))
    all_types = sorted(set(labels.tolist()))

    for (tx, ty), g in grp:
        n = len(g)
        if n == 0:
            continue
        tumf = float(g["tumor"].mean())
        immf = float(g["immune"].mean())
        type_fracs = {t: float((g["label"] == t).mean()) for t in all_types}
        rows.append({
            "ix": tx, "iy": ty, "n_nodes": n,
            "tumor_frac": tumf, "immune_frac": immf,
            **{("frac_%s" % t): type_fracs[t] for t in all_types},
        })
        if n >= min_nodes and tumf >= tumor_frac_min and immf >= immune_frac_min:
            balance = 2.0 * min(tumf, immf) / (tumf + immf) if (tumf + immf) > 0 else 0.0
            iscore = balance * (tumf + immf) * float(np.log1p(n))
            node_idx = g["node"].to_numpy()
            patches.append(PatchSpec(
                dataset_id=ds_id, ix=int(tx), iy=int(ty),
                x0=x0g + tx * patch_um, y0=y0g + ty * patch_um,
                x1=x0g + (tx + 1) * patch_um, y1=y0g + (ty + 1) * patch_um,
                node_idx=node_idx, n_nodes=n,
                tumor_frac=tumf, immune_frac=immf,
                type_fracs=type_fracs, interface_score=iscore,
            ))

    tiles_df = pd.DataFrame(rows).sort_values(["ix", "iy"]).reset_index(drop=True)

    if rank_by == "immune":
        patches.sort(key=lambda p: (p.immune_frac, p.n_nodes), reverse=True)
    elif rank_by == "nodes":
        patches.sort(key=lambda p: p.n_nodes, reverse=True)
    else:
        patches.sort(key=lambda p: p.interface_score, reverse=True)

    if top_n is not None:
        patches = patches[:top_n]
    return patches, tiles_df


# --------------------------------------------------------------------------- #
# 5) patch -> df_aug-equivalent frame (x, y, gene_<SYMBOL>) for the core pipeline
# --------------------------------------------------------------------------- #
def patch_to_dataframe(
    sd: SpatialData,
    patch: PatchSpec,
    genes: Optional[Sequence[str]] = None,
    add_dummy_pred: bool = True,
) -> pd.DataFrame:
    """
    Build the `df_aug`-equivalent frame for one patch: columns x, y, gene_<G>
    with REAL normalized expression (no augmentation, no synthesis).

    `add_dummy_pred` adds constant pred/prob columns so the frame also satisfies
    code paths that expect them; the SpeF-Phixer field/phi/bootstrap stages only
    use x, y and gene_* columns.
    """
    idx = patch.node_idx
    genes_use = [g.upper() for g in genes] if genes is not None else list(sd.genes)
    gidx = sd.gene_index()
    genes_use = [g for g in genes_use if g in gidx]
    cols_pos = [gidx[g] for g in genes_use]

    sub = sd.expr[idx, :][:, cols_pos]
    dense = np.asarray(sub.todense(), dtype=np.float32)

    data = {"x": sd.coords[idx, 0].astype(np.float32),
            "y": sd.coords[idx, 1].astype(np.float32)}
    for j, g in enumerate(genes_use):
        data["gene_%s" % g] = dense[:, j]
    df = pd.DataFrame(data)
    if add_dummy_pred:
        df.insert(2, "pred", "cell")
        df.insert(3, "prob", np.float32(1.0))
    return df


# --------------------------------------------------------------------------- #
# optional QC scatter
# --------------------------------------------------------------------------- #
def plot_patch_overview(
    sd: SpatialData,
    patches: Sequence[PatchSpec],
    labels: np.ndarray,
    out_png: str,
    patch_um: float = DEFAULT_PATCH_UM,
    max_points: int = 200000,
) -> None:
    """Scatter of nodes colored by proxy type, with selected patches boxed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = sd.n_nodes
    sel = np.arange(n)
    if n > max_points:
        sel = np.random.default_rng(0).choice(n, max_points, replace=False)
    palette = {
        "tumor": "#d62728", "cd8t": "#1f77b4", "trm": "#17becf",
        "bcell": "#9467bd", "myeloid": "#2ca02c", "stroma": "#8c564b",
        "endo": "#e377c2", "unassigned": "#dddddd",
    }
    cols = [palette.get(l, "#999999") for l in labels[sel]]
    fig, ax = plt.subplots(figsize=(9, 9 * (sd.coords[:, 1].ptp() / max(sd.coords[:, 0].ptp(), 1))))
    ax.scatter(sd.coords[sel, 0], sd.coords[sel, 1], s=1, c=cols, linewidths=0)
    for p in patches:
        ax.add_patch(Rectangle((p.x0, p.y0), patch_um, patch_um,
                               fill=False, edgecolor="black", linewidth=1.2))
        ax.text(p.x0, p.y0, p.patch_id().split("_", 1)[1], fontsize=6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    ax.set_title("%s: proxy cell types + interface patches" % sd.meta.get("dataset_id"))
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=c, label=t)
               for t, c in palette.items()]
    ax.legend(handles=handles, markerscale=3, fontsize=7, loc="upper right")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    import argparse
    try:
        from .io_spatial import load, describe
    except Exception:
        from io_spatial import load, describe  # type: ignore

    p = argparse.ArgumentParser(description="Select tumor-immune interface patches.")
    p.add_argument("--path", required=True)
    p.add_argument("--platform", choices=["xenium", "visium_hd"], default=None)
    p.add_argument("--bin-um", type=int, default=8)
    p.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM)
    p.add_argument("--min-nodes", type=int, default=150)
    p.add_argument("--tumor-frac-min", type=float, default=0.20)
    p.add_argument("--immune-frac-min", type=float, default=0.10)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--rank-by", choices=["interface", "immune", "nodes"], default="interface")
    p.add_argument("--plot", default=None, help="optional QC scatter PNG path")
    args = p.parse_args(argv)

    kw = {}
    if args.platform == "visium_hd":
        kw["bin_um"] = args.bin_um
    sd = load(args.path, platform=args.platform, **kw)
    print(describe(sd))
    labels, used = assign_cell_types(sd)
    print("\nmarkers used per type:")
    for t, gs in used.items():
        print("  %-8s: %s" % (t, ", ".join(gs)))
    patches, tiles = select_interface_patches(
        sd, patch_um=args.patch_um, labels=labels,
        min_nodes=args.min_nodes, tumor_frac_min=args.tumor_frac_min,
        immune_frac_min=args.immune_frac_min, top_n=args.top_n, rank_by=args.rank_by,
    )
    print("\ntiles total: %d | qualifying interface patches (top %d shown):"
          % (len(tiles), len(patches)))
    for p_ in patches:
        print("  %s  n=%4d  tumor=%.2f immune=%.2f  score=%.2f  [x %.0f-%.0f, y %.0f-%.0f um]"
              % (p_.patch_id(), p_.n_nodes, p_.tumor_frac, p_.immune_frac,
                 p_.interface_score, p_.x0, p_.x1, p_.y0, p_.y1))
    if args.plot:
        plot_patch_overview(sd, patches, labels, args.plot, patch_um=args.patch_um)
        print("\nwrote QC scatter -> %s" % args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
