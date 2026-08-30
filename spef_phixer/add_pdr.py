# -*- coding: utf-8 -*-
"""
spef_phixer.add_pdr
===================

Compute the path-drawing-rate (PDR: real vs null, Table 3/4 metric) for an
ALREADY-COMPLETED real_data run, **without re-running the bootstrap**. Each
patch folder produced by real_data already contains everything PDR needs:

    phi_reports/representative_mapped_cells.csv   -> rep_cells (x, y, gene_*)
    phi_reports/consensus_triplets_gam.csv        -> mediated / converged flags

This scans every ``patch_*`` under --out, writes ``phi_reports/pdr_summary.csv``
per patch, and dataset-level ``pdr_by_patch.csv`` + ``pdr_pooled.csv``.

    python -m spef_phixer.add_pdr --out X:\\st\\out\\A\\xenium_crc

Safe to re-run; it only adds PDR files and never touches the consensus outputs.
"""

from __future__ import annotations

__version__ = "1.1.0"

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

try:
    from .real_data import compute_pdr, _pool_pdr
    from .patch_select import DEFAULT_PATCH_UM
except ImportError:
    from real_data import compute_pdr, _pool_pdr  # type: ignore
    from patch_select import DEFAULT_PATCH_UM      # type: ignore


def _patch_width_map(out: Path) -> Dict[str, float]:
    """patch_id -> width (um) from selected_patches.csv, if present."""
    sp = out / "selected_patches.csv"
    if not sp.exists():
        return {}
    try:
        df = pd.read_csv(sp)
        if {"patch_id", "x0_um", "x1_um"}.issubset(df.columns):
            return {str(r["patch_id"]): float(r["x1_um"]) - float(r["x0_um"])
                    for _, r in df.iterrows()}
    except Exception:
        pass
    return {}


def add_pdr(out_dir: os.PathLike, *, max_per_mode: int = 300,
            seed: int = 12345, patch_um: float = DEFAULT_PATCH_UM,
            overwrite: bool = False) -> Optional[pd.DataFrame]:
    out = Path(out_dir)
    width_map = _patch_width_map(out)
    patch_dirs = sorted(d for d in out.glob("patch_*") if d.is_dir())
    if not patch_dirs:
        raise SystemExit("no patch_* folders under %s" % out)

    per_patch: List[pd.DataFrame] = []
    for d in patch_dirs:
        rep = d / "phi_reports"
        cells = rep / "representative_mapped_cells.csv"
        gam = rep / "consensus_triplets_gam.csv"
        if not cells.exists() or not gam.exists():
            print("[add_pdr] skip %s (missing rep_cells or gam csv)" % d.name)
            continue
        out_csv = rep / "pdr_summary.csv"
        if out_csv.exists() and not overwrite:
            try:
                tab = pd.read_csv(out_csv)
                pid = _pid(d)
                tab.insert(0, "patch_id", pid)
                per_patch.append(tab)
                print("[add_pdr] %s: existing pdr_summary.csv reused" % d.name)
                continue
            except Exception:
                pass

        df_expr = pd.read_csv(cells)
        gam_df = pd.read_csv(gam)
        pid = _pid(d)
        pw = width_map.get(pid, patch_um)
        try:
            res = compute_pdr(df_expr, gam_df, patch_width=pw,
                              seed=seed, max_per_mode=max_per_mode,
                              out_csv=str(out_csv))
            tab = res["pdr_table"]
        except Exception as e:
            print("[add_pdr][ERROR] %s -> %s" % (d.name, e))
            continue
        if tab is not None and len(tab):
            t = tab.copy(); t.insert(0, "patch_id", pid)
            per_patch.append(t)
            print("[add_pdr] %s: PDR done (%s)" %
                  (d.name, ", ".join("%s real_pdr=%.2f null_pdr=%.2f p=%.1e"
                                     % (r["mode"], r["real_pdr"], r["null_pdr"], r["fisher_p"])
                                     for _, r in tab.iterrows())))

    if not per_patch:
        print("[add_pdr] no PDR tables produced.")
        return None
    by_patch = pd.concat(per_patch, ignore_index=True)
    by_patch.to_csv(out / "pdr_by_patch.csv", index=False)
    pooled = _pool_pdr(by_patch)
    pooled.to_csv(out / "pdr_pooled.csv", index=False)
    print("\n[add_pdr] pooled PDR:\n" + pooled.to_string(index=False))
    print("\n[add_pdr] wrote %s and %s"
          % (out / "pdr_by_patch.csv", out / "pdr_pooled.csv"))
    return pooled


def _pid(patch_dir: Path) -> str:
    import re
    m = re.match(r"patch_\d+_(.+)$", patch_dir.name)
    return m.group(1) if m else patch_dir.name


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Add PDR to an existing real_data run (no bootstrap).")
    p.add_argument("--out", required=True, help="dataset output dir (contains patch_* folders)")
    p.add_argument("--max-per-mode", type=int, default=300)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM,
                   help="fallback patch width if selected_patches.csv is absent")
    p.add_argument("--overwrite", action="store_true",
                   help="recompute even if pdr_summary.csv already exists")
    args = p.parse_args(argv)
    add_pdr(args.out, max_per_mode=args.max_per_mode, seed=args.seed,
            patch_um=args.patch_um, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
