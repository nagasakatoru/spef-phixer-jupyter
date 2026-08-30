# -*- coding: utf-8 -*-
"""
spef_phixer.io_spatial
======================

Load public spatial-transcriptomics datasets (10x **Xenium** and 10x
**Visium HD**) into a single, platform-agnostic intermediate representation
that the SpeF-Phixer pipeline can consume directly -- **without** the
scRNA-seq -> WSI probabilistic mapping step (real measured expression on real
coordinates, and no cell densification/augmentation).

The intermediate is a :class:`SpatialData`:

    coords     : (N, 2) float32 array of node centroids in MICRONS  (x, y)
    expr       : scipy.sparse CSR (N nodes x G genes), normalized+log1p
    raw_counts : scipy.sparse CSR (N x G), integer library counts (Gene Expr only)
    genes      : list[str] of length G (upper-case HGNC symbols, de-duplicated)
    barcodes   : list[str] of length N (cell_id / bin barcode)
    meta       : dict (platform, dataset_id, bin_um, n_nodes, n_genes, ...)

A "node" is a single cell for Xenium and a single square bin for Visium HD.

Confirmed against real 10x outputs (2026-08):
  Xenium    outs/: cell_feature_matrix.h5 (matrix group, CSC, shape=[features, cells];
                   feature_type in {Gene Expression, Negative Control Probe,
                   Negative Control Codeword}); cells.parquet with
                   x_centroid,y_centroid,transcript_counts,total_counts,...
  Visium HD binned_outputs/square_0NNum/: filtered_feature_bc_matrix.h5 and
                   spatial/{tissue_positions.parquet, scalefactors_json.json}.
                   tissue_positions has barcode,in_tissue,array_row,array_col,
                   pxl_row_in_fullres,pxl_col_in_fullres (NO micron columns;
                   convert with scalefactors' microns_per_pixel).

Only numpy/scipy/pandas/h5py are required (pyarrow via pandas for parquet).
scanpy is NOT needed.
"""


from __future__ import annotations

__version__ = "1.1.0"

import gzip
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    import h5py
except Exception as exc:  # pragma: no cover
    raise ImportError("io_spatial requires h5py (pip install h5py)") from exc


# --------------------------------------------------------------------------- #
# container
# --------------------------------------------------------------------------- #
@dataclass
class SpatialData:
    coords: np.ndarray                      # (N, 2) float32, microns
    expr: sp.csr_matrix                     # (N, G) normalized + log1p
    genes: List[str]
    barcodes: List[str]
    meta: Dict[str, object] = field(default_factory=dict)
    raw_counts: Optional[sp.csr_matrix] = None   # (N, G) integer counts

    @property
    def n_nodes(self) -> int:
        return self.coords.shape[0]

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    def gene_index(self) -> Dict[str, int]:
        return {g: i for i, g in enumerate(self.genes)}

    def subset_genes(self, wanted: Sequence[str]) -> "SpatialData":
        """Return a copy restricted to `wanted` genes (order preserved, missing skipped)."""
        idx_map = self.gene_index()
        cols, kept = [], []
        for g in wanted:
            gu = g.upper()
            if gu in idx_map:
                cols.append(idx_map[gu])
                kept.append(gu)
        if not cols:
            raise ValueError("none of the requested genes are present in this dataset")
        cols = np.asarray(cols, dtype=np.int64)
        expr = self.expr[:, cols].tocsr()
        raw = self.raw_counts[:, cols].tocsr() if self.raw_counts is not None else None
        meta = dict(self.meta)
        meta["n_genes"] = len(kept)
        meta["gene_subset"] = True
        return SpatialData(self.coords, expr, kept, self.barcodes, meta, raw)

    def to_dataframe(self, genes: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """
        Wide dataframe with columns: x, y, <gene_1>_field-ready expression ...
        Column naming matches the SpeF-Phixer convention `gene_<NAME>` so the
        existing field-construction code can consume it. Dense -- use a gene
        subset for Visium HD (tens of thousands of genes) to avoid huge frames.
        """
        sd = self.subset_genes(genes) if genes is not None else self
        dense = np.asarray(sd.expr.todense(), dtype=np.float32)
        cols = {"x": sd.coords[:, 0], "y": sd.coords[:, 1]}
        for j, g in enumerate(sd.genes):
            cols["gene_%s" % g] = dense[:, j]
        df = pd.DataFrame(cols)
        df.insert(0, "cell_id", sd.barcodes)
        return df


# --------------------------------------------------------------------------- #
# low-level 10x .h5 reader (Cell Ranger / Xenium onboard format)
# --------------------------------------------------------------------------- #
def _decode(arr) -> List[str]:
    return [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in arr]


def read_10x_h5(
    path: os.PathLike,
    keep_feature_type: str = "Gene Expression",
) -> Tuple[sp.csr_matrix, List[str], List[str]]:
    """
    Read a 10x .h5 (v2/v3 'matrix' group, CSC storage, shape=[features, cells]).

    Returns
    -------
    expr_csr : (n_cells, n_features_kept) CSR integer counts (cells as rows)
    gene_names : list[str]  (feature 'name' for kept features)
    barcodes   : list[str]
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        if "matrix" not in f:
            raise ValueError("not a 10x matrix h5 (no 'matrix' group): %s" % path)
        m = f["matrix"]
        shape = tuple(int(x) for x in m["shape"][:])          # (n_features, n_cells)
        data = m["data"][:]
        indices = m["indices"][:]
        indptr = m["indptr"][:]
        # 10x stores CSC: columns == cells; indptr length == n_cells + 1
        csc = sp.csc_matrix((data, indices, indptr), shape=shape)  # features x cells
        feats = m["features"]
        ftype = np.asarray(_decode(feats["feature_type"][:]))
        names = np.asarray(_decode(feats["name"][:]))
        barcodes = _decode(m["barcodes"][:])

    if keep_feature_type is not None:
        keep = np.where(ftype == keep_feature_type)[0]
        if keep.size == 0:
            raise ValueError("no features of type %r in %s (present: %s)"
                             % (keep_feature_type, path.name, sorted(set(ftype))))
        csc = csc[keep, :]
        names = names[keep]

    # -> cells x genes CSR
    expr = csc.T.tocsr()
    expr.eliminate_zeros()
    return expr, list(names), list(barcodes)


# --------------------------------------------------------------------------- #
# gene-name harmonization (upper-case HGNC + collapse duplicates by summation)
# --------------------------------------------------------------------------- #
def harmonize_genes(
    expr: sp.csr_matrix, genes: Sequence[str]
) -> Tuple[sp.csr_matrix, List[str]]:
    genes_u = [g.upper() for g in genes]
    if len(set(genes_u)) == len(genes_u):
        return expr, genes_u
    # collapse duplicate columns by summing them (rare but must be exact)
    uniq: List[str] = []
    seen: Dict[str, int] = {}
    col_to_group = np.empty(len(genes_u), dtype=np.int64)
    for j, g in enumerate(genes_u):
        if g not in seen:
            seen[g] = len(uniq)
            uniq.append(g)
        col_to_group[j] = seen[g]
    n_group = len(uniq)
    # (G_old x G_new) 0/1 mapping; expr (N x G_old) @ M -> (N x G_new)
    M = sp.csr_matrix(
        (np.ones(len(genes_u)), (np.arange(len(genes_u)), col_to_group)),
        shape=(len(genes_u), n_group),
    )
    collapsed = (expr @ M).tocsr()
    return collapsed, uniq


# --------------------------------------------------------------------------- #
# normalization: library-size -> target_sum -> log1p  (no augmentation)
# --------------------------------------------------------------------------- #
def normalize_log1p(
    counts: sp.csr_matrix,
    denom: Optional[np.ndarray] = None,
    target_sum: Optional[float] = None,
) -> sp.csr_matrix:
    """
    Per-node library-size normalization followed by log1p.

    denom       : optional per-node divisor (e.g. Xenium transcript_counts).
                  Defaults to the per-node sum of the (gene-only) count matrix.
    target_sum  : scale factor after normalization. Defaults to the median of
                  the positive denominators (scanpy-style median normalization).
    """
    counts = counts.tocsr().astype(np.float32)
    if denom is None:
        denom = np.asarray(counts.sum(axis=1)).ravel()
    denom = np.asarray(denom, dtype=np.float64).ravel()
    pos = denom[denom > 0]
    if target_sum is None:
        target_sum = float(np.median(pos)) if pos.size else 1.0
    scale = np.zeros_like(denom)
    nz = denom > 0
    scale[nz] = target_sum / denom[nz]
    D = sp.diags(scale.astype(np.float32))
    normed = (D @ counts).tocsr()
    normed.data = np.log1p(normed.data)
    return normed


# --------------------------------------------------------------------------- #
# Xenium loader
# --------------------------------------------------------------------------- #
def load_xenium(
    raw_dir: os.PathLike,
    *,
    dataset_id: Optional[str] = None,
    target_sum: Optional[float] = None,
    min_counts: int = 0,
) -> SpatialData:
    """
    Load a Xenium onboard-analysis `outs` folder.

    Requires cell_feature_matrix.h5 and cells.parquet (or cells.csv.gz) in raw_dir.
    Uses Gene Expression features only; drops Negative Control probes/codewords.
    Coordinates come from x_centroid/y_centroid (microns). Normalization divisor
    is transcript_counts (gene-only) when available, else the gene-count sum.
    """
    raw = Path(raw_dir)
    h5 = raw / "cell_feature_matrix.h5"
    if not h5.exists():
        raise FileNotFoundError("missing %s" % h5)
    expr, genes, barcodes = read_10x_h5(h5, keep_feature_type="Gene Expression")
    expr, genes = harmonize_genes(expr, genes)

    cells = _read_cells_table(raw)
    # align expression rows (h5 barcode order) to the cells table via cell_id
    cells = cells.set_index("cell_id")
    bc_index = pd.Index(barcodes)
    common = bc_index.intersection(cells.index)
    if len(common) == 0:
        raise ValueError("no overlap between h5 barcodes and cells.parquet cell_id")
    # positions of common barcodes in the h5 order
    pos = bc_index.get_indexer(common)
    expr = expr[pos, :]
    sub = cells.loc[common]
    coords = np.column_stack([
        sub["x_centroid"].to_numpy(dtype=np.float32),
        sub["y_centroid"].to_numpy(dtype=np.float32),
    ])
    denom = (sub["transcript_counts"].to_numpy(dtype=np.float64)
             if "transcript_counts" in sub.columns else None)
    kept_bc = list(common)

    n_drop = len(barcodes) - len(common)
    expr, coords, kept_bc, denom = _filter_min_counts(expr, coords, kept_bc, denom, min_counts)

    norm = normalize_log1p(expr, denom=denom, target_sum=target_sum)
    meta = {
        "platform": "xenium",
        "dataset_id": dataset_id or raw.parent.name,
        "bin_um": None,
        "n_nodes": int(expr.shape[0]),
        "n_genes": int(expr.shape[1]),
        "unmatched_barcodes_dropped": int(n_drop),
        "source": str(raw),
    }
    return SpatialData(coords, norm, genes, kept_bc, meta, raw_counts=expr)


def _read_cells_table(raw: Path) -> pd.DataFrame:
    pq = raw / "cells.parquet"
    if pq.exists():
        df = pd.read_parquet(pq, columns=None)
    else:
        cg = raw / "cells.csv.gz"
        if not cg.exists():
            raise FileNotFoundError("missing cells.parquet and cells.csv.gz in %s" % raw)
        df = pd.read_csv(cg)
    if "cell_id" not in df.columns:
        # some exports name it differently
        for alt in ("cell_ID", "CellID", "id"):
            if alt in df.columns:
                df = df.rename(columns={alt: "cell_id"})
                break
    need = {"cell_id", "x_centroid", "y_centroid"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError("cells table missing columns: %s (have %s)"
                         % (sorted(missing), list(df.columns)))
    df["cell_id"] = df["cell_id"].astype(str)
    return df


# --------------------------------------------------------------------------- #
# Visium HD loader
# --------------------------------------------------------------------------- #
def load_visium_hd(
    raw_dir: os.PathLike,
    *,
    bin_um: int = 8,
    dataset_id: Optional[str] = None,
    target_sum: Optional[float] = None,
    in_tissue_only: bool = True,
    min_counts: int = 0,
) -> SpatialData:
    """
    Load a Visium HD `binned_outputs` folder at the requested bin size.

    Locates binned_outputs/square_0{bin}um/ with filtered_feature_bc_matrix.h5
    and spatial/{tissue_positions.parquet, scalefactors_json.json}. Pixel
    coordinates are converted to microns via scalefactors' microns_per_pixel
    (x = pxl_col * mpp, y = pxl_row * mpp).
    """
    raw = Path(raw_dir)
    base = _find_visium_bin_dir(raw, bin_um)
    h5 = base / "filtered_feature_bc_matrix.h5"
    if not h5.exists():
        raise FileNotFoundError("missing %s" % h5)
    expr, genes, barcodes = read_10x_h5(h5, keep_feature_type="Gene Expression")
    expr, genes = harmonize_genes(expr, genes)

    spatial = base / "spatial"
    pos = pd.read_parquet(spatial / "tissue_positions.parquet")
    with open(spatial / "scalefactors_json.json", "r", encoding="utf-8") as fh:
        sf = json.load(fh)
    mpp = float(sf.get("microns_per_pixel")
                or sf.get("microns_per_pixel_fullres")
                or _mpp_from_bin(sf, bin_um))

    pos = pos.copy()
    pos["barcode"] = pos["barcode"].astype(str)
    if in_tissue_only and "in_tissue" in pos.columns:
        pos = pos[pos["in_tissue"] == 1]
    pos = pos.set_index("barcode")

    bc_index = pd.Index(barcodes)
    common = bc_index.intersection(pos.index)
    if len(common) == 0:
        raise ValueError("no overlap between matrix barcodes and tissue_positions")
    p = bc_index.get_indexer(common)
    expr = expr[p, :]
    sub = pos.loc[common]
    x_um = sub["pxl_col_in_fullres"].to_numpy(dtype=np.float64) * mpp
    y_um = sub["pxl_row_in_fullres"].to_numpy(dtype=np.float64) * mpp
    coords = np.column_stack([x_um, y_um]).astype(np.float32)
    kept_bc = list(common)

    n_drop = len(barcodes) - len(common)
    expr, coords, kept_bc, _ = _filter_min_counts(expr, coords, kept_bc, None, min_counts)

    norm = normalize_log1p(expr, denom=None, target_sum=target_sum)
    meta = {
        "platform": "visium_hd",
        "dataset_id": dataset_id or raw.parent.name,
        "bin_um": int(bin_um),
        "microns_per_pixel": mpp,
        "n_nodes": int(expr.shape[0]),
        "n_genes": int(expr.shape[1]),
        "unmatched_barcodes_dropped": int(n_drop),
        "source": str(base),
    }
    return SpatialData(coords, norm, genes, kept_bc, meta, raw_counts=expr)


def _find_visium_bin_dir(raw: Path, bin_um: int) -> Path:
    name = "square_%03dum" % int(bin_um)
    for cand in (raw / "binned_outputs" / name, raw / name, raw):
        if (cand / "filtered_feature_bc_matrix.h5").exists():
            return cand
    raise FileNotFoundError(
        "could not find %s/filtered_feature_bc_matrix.h5 under %s" % (name, raw)
    )


def _mpp_from_bin(sf: dict, bin_um: int) -> float:
    # fallback: bin_size_um / bin_size_in_pixels if microns_per_pixel absent
    bs_um = float(sf.get("bin_size_um", bin_um))
    bs_px = sf.get("spot_diameter_fullres")
    if bs_px:
        return bs_um / float(bs_px)
    raise KeyError("scalefactors lacks microns_per_pixel and a usable fallback")


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _filter_min_counts(expr, coords, barcodes, denom, min_counts):
    if min_counts and min_counts > 0:
        libsize = np.asarray(expr.sum(axis=1)).ravel()
        keep = np.where(libsize >= min_counts)[0]
        expr = expr[keep, :]
        coords = coords[keep, :]
        barcodes = [barcodes[i] for i in keep]
        if denom is not None:
            denom = denom[keep]
    return expr, coords, barcodes, denom


# --------------------------------------------------------------------------- #
# auto-detect + describe
# --------------------------------------------------------------------------- #
def detect_platform(raw_dir: os.PathLike) -> str:
    raw = Path(raw_dir)
    meta = raw.parent / "dataset_meta.json"
    if meta.exists():
        try:
            p = json.load(open(meta, encoding="utf-8")).get("platform")
            if p in ("xenium", "visium_hd"):
                return p
        except Exception:
            pass
    if (raw / "cell_feature_matrix.h5").exists() and (
        (raw / "cells.parquet").exists() or (raw / "cells.csv.gz").exists()
    ):
        return "xenium"
    if (raw / "binned_outputs").exists() or any(
        (raw / ("square_%03dum" % b)).exists() for b in (2, 8, 16)
    ):
        return "visium_hd"
    raise ValueError("cannot auto-detect platform under %s" % raw)


def load(raw_dir: os.PathLike, platform: Optional[str] = None, **kw) -> SpatialData:
    """Auto-dispatch to the right loader (platform auto-detected if not given)."""
    plat = platform or detect_platform(raw_dir)
    if plat == "xenium":
        return load_xenium(raw_dir, **kw)
    if plat == "visium_hd":
        return load_visium_hd(raw_dir, **kw)
    raise ValueError("unknown platform: %s" % plat)


def describe(sd: SpatialData) -> str:
    x, y = sd.coords[:, 0], sd.coords[:, 1]
    libsize = np.asarray(sd.raw_counts.sum(axis=1)).ravel() if sd.raw_counts is not None else None
    nnz_per_node = np.asarray((sd.expr > 0).sum(axis=1)).ravel()
    lines = [
        "SpatialData [%s] dataset=%s" % (sd.meta.get("platform"), sd.meta.get("dataset_id")),
        "  nodes           : %d" % sd.n_nodes,
        "  genes           : %d" % sd.n_genes,
        "  bin_um          : %s" % sd.meta.get("bin_um"),
        "  x range (um)    : %.1f .. %.1f  (span %.1f)" % (x.min(), x.max(), x.max() - x.min()),
        "  y range (um)    : %.1f .. %.1f  (span %.1f)" % (y.min(), y.max(), y.max() - y.min()),
        "  median genes/node: %.0f" % np.median(nnz_per_node),
    ]
    if libsize is not None:
        lines.append("  median counts/node: %.0f" % np.median(libsize))
    if sd.meta.get("unmatched_barcodes_dropped"):
        lines.append("  dropped (unmatched): %d" % sd.meta["unmatched_barcodes_dropped"])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI: sanity-check a dataset folder
# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Load a Xenium/Visium HD folder and print a sanity summary.")
    p.add_argument("--path", required=True, help="raw dir (…/<dataset>/raw)")
    p.add_argument("--platform", choices=["xenium", "visium_hd"], default=None)
    p.add_argument("--bin-um", type=int, default=8, help="Visium HD bin size (default 8)")
    p.add_argument("--min-counts", type=int, default=0)
    args = p.parse_args(argv)
    kw = {"min_counts": args.min_counts}
    if args.platform == "visium_hd" or (args.platform is None and
                                        detect_platform(args.path) == "visium_hd"):
        kw["bin_um"] = args.bin_um
    sd = load(args.path, platform=args.platform, **kw)
    print(describe(sd))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
