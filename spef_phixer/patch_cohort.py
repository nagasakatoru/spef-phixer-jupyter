#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_cohort.py -- Pick a patch cohort stratified by microenvironment.

``patch_select.select_interface_patches`` ranks tiles by one criterion, the
tumour-immune interface, so every patch it returns is the same kind of place.
That is what Experiment A wants, but a downstream cross-patch model (dcg.py) is
estimating how regulatory structure *differs* between microenvironments, and a
cohort with no variety gives it nothing to work with: its synthetic validation
used eighteen patches across six microenvironments, several patches each.

This module reuses the tile table ``select_interface_patches`` already returns --
every non-empty tile with its full composition -- labels each tile with a
microenvironment by threshold rules, and takes the top patches from each label.
The rules are deliberately explicit rather than clustered, so a cohort can be
described in a paper and reproduced from the thresholds alone.

It also writes ``menv_of_patch.json``, keyed by the patch directory name that
real_data.py creates, which is exactly the ``patch_id`` dcg.py derives from
``patch_dir.name``. dcg.py raises when a patch id is missing from that file, so
the mapping is written after the run, covering only patches that produced output.

Hepatocytes have no panel in ``DEFAULT_PANELS``; ``LIVER_PANELS`` adds one here
instead of changing that constant, which would alter cell typing for every
existing dataset.

Note on tile size: a 146.766 um tile is 0.0215 mm^2, so 150 cells means about
6,970 cells/mm^2. Hepatocytes are 20-30 um across and cannot reach it -- roughly
30-68 fit in a tile -- so a parenchymal microenvironment needs min_nodes near 60.
``summarise_thresholds`` prints what each candidate threshold would yield.
"""
from __future__ import annotations

__version__ = "1.2.1"

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:                      # package import
    from .patch_select import (DEFAULT_PANELS, PatchSpec, assign_cell_types,
                               select_interface_patches, DEFAULT_PATCH_UM)
except ImportError:       # script mode
    from patch_select import (DEFAULT_PANELS, PatchSpec, assign_cell_types,   # type: ignore
                              select_interface_patches, DEFAULT_PATCH_UM)


# Hepatocyte markers present in the Xenium Human Multi-Tissue and Cancer panel
# with the liver add-on. ALB is NOT in that panel, which is why it is absent.
LIVER_PANELS: Dict[str, List[str]] = dict(DEFAULT_PANELS)
LIVER_PANELS["hepatocyte"] = ["HNF4A", "APOA1", "CYP3A4", "APOA2", "TTR", "TF"]

PANEL_SETS: Dict[str, Dict[str, List[str]]] = {
    "default": DEFAULT_PANELS,
    "liver": LIVER_PANELS,
}

# Cell types grouped into the compartments the rules are written in terms of.
COMPARTMENTS: Dict[str, Tuple[str, ...]] = {
    "epi":        ("tumor",),
    "immune":     ("cd8t", "trm", "bcell", "myeloid"),
    "stroma":     ("stroma",),
    "endo":       ("endo",),
    "parenchyma": ("hepatocyte",),
}

# Microenvironment rules, tried in order; the first match wins, so put the
# specific ones before the permissive ones. Each entry is a dict of
# compartment -> (low, high) with None meaning unbounded.
MICROENVIRONMENTS: List[Tuple[str, Dict[str, Tuple[Optional[float], Optional[float]]]]] = [
    ("parenchyma_dominant", {"parenchyma": (0.50, None), "immune": (None, 0.15)}),
    ("epi_dominant",        {"epi": (0.50, None), "immune": (None, 0.10)}),
    ("immune_dominant",     {"immune": (0.40, None), "epi": (None, 0.15)}),
    ("stroma_dominant",     {"stroma": (0.45, None), "epi": (None, 0.15),
                             "immune": (None, 0.15)}),
    ("epi_immune",          {"epi": (0.20, None), "immune": (0.15, None)}),
    ("epi_stroma",          {"epi": (0.20, None), "stroma": (0.25, None),
                             "immune": (None, 0.12)}),
    ("epi_parenchyma",      {"epi": (0.15, None), "parenchyma": (0.25, None)}),
    ("mixed",               {}),                       # catch-all
]

UNASSIGNED = "unassigned"


# --------------------------------------------------------------------------- #
def compartment_fractions(tiles: pd.DataFrame) -> pd.DataFrame:
    """Add one column per compartment, summing the frac_<type> columns it covers."""
    out = tiles.copy()
    for comp, types in COMPARTMENTS.items():
        cols = [("frac_%s" % t) for t in types if ("frac_%s" % t) in out.columns]
        out["comp_%s" % comp] = out[cols].sum(axis=1) if cols else 0.0
    col = "frac_%s" % UNASSIGNED
    out["comp_unassigned"] = out[col] if col in out.columns else 0.0
    return out


def _matches(row: pd.Series, rule: Dict[str, Tuple[Optional[float], Optional[float]]]) -> bool:
    for comp, (lo, hi) in rule.items():
        v = float(row.get("comp_%s" % comp, 0.0))
        if lo is not None and v < lo:
            return False
        if hi is not None and v >= hi:
            return False
    return True


def label_microenvironments(tiles: pd.DataFrame) -> pd.DataFrame:
    """Add a ``menv`` column, assigning the first rule each tile satisfies."""
    out = compartment_fractions(tiles)
    names = []
    for _, row in out.iterrows():
        hit = "mixed"
        for name, rule in MICROENVIRONMENTS:
            if _matches(row, rule):
                hit = name
                break
        names.append(hit)
    out["menv"] = names
    return out


def summarise_thresholds(
    tiles: pd.DataFrame,
    candidates: Sequence[int] = (40, 60, 80, 100, 150),
) -> pd.DataFrame:
    """Tiles per microenvironment at several min_nodes values, as a table."""
    lab = label_microenvironments(tiles)
    rows = []
    for m in sorted(lab["menv"].unique()):
        r = {"menv": m}
        for c in candidates:
            r["n>=%d" % c] = int(((lab["menv"] == m) & (lab["n_nodes"] >= c)).sum())
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("n>=%d" % candidates[0], ascending=False)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
def select_cohort(
    sd,
    *,
    patch_um: float = DEFAULT_PATCH_UM,
    panels: Optional[Dict[str, List[str]]] = None,
    min_nodes: int = 150,
    per_menv: int = 3,
    menvs: Optional[Sequence[str]] = None,
    drop_mixed: bool = False,
    labels: Optional[np.ndarray] = None,
) -> Tuple[List[PatchSpec], pd.DataFrame, Dict[str, str]]:
    """
    Pick up to ``per_menv`` patches from each microenvironment.

    Returns (patches, labelled tile table, patch_id -> microenvironment). Patches
    come back ordered by microenvironment then by cell count, so a truncated run
    still covers several microenvironments rather than exhausting one.
    """
    if labels is None:
        labels, _ = assign_cell_types(sd, panels=panels)

    # Reuse the tiling and composition work, with the interface gates opened up:
    # this module does its own selection from the full tile table.
    _, tiles = select_interface_patches(
        sd, patch_um=patch_um, labels=labels, min_nodes=min_nodes,
        tumor_frac_min=0.0, immune_frac_min=0.0, top_n=None)
    lab = label_microenvironments(tiles)

    x = sd.coords[:, 0]
    y = sd.coords[:, 1]
    x0g, y0g = float(x.min()), float(y.min())
    ix = np.floor((x - x0g) / patch_um).astype(np.int64)
    iy = np.floor((y - y0g) / patch_um).astype(np.int64)
    ds_id = str(sd.meta.get("dataset_id", "dataset"))
    all_types = sorted(set(np.asarray(labels).tolist()))

    wanted = list(menvs) if menvs else [n for n, _ in MICROENVIRONMENTS]
    if drop_mixed and "mixed" in wanted:
        wanted.remove("mixed")

    patches: List[PatchSpec] = []
    menv_of: Dict[str, str] = {}
    for name in wanted:
        sub = lab[(lab["menv"] == name) & (lab["n_nodes"] >= min_nodes)]
        if sub.empty:
            continue
        sub = sub.sort_values("n_nodes", ascending=False).head(int(per_menv))
        for _, row in sub.iterrows():
            tx, ty = int(row["ix"]), int(row["iy"])
            sel = np.where((ix == tx) & (iy == ty))[0]
            if sel.size == 0:
                continue
            lv = np.asarray(labels)[sel]
            type_fracs = {t: float((lv == t).mean()) for t in all_types}
            p = PatchSpec(
                dataset_id=ds_id, ix=tx, iy=ty,
                x0=x0g + tx * patch_um, y0=y0g + ty * patch_um,
                x1=x0g + (tx + 1) * patch_um, y1=y0g + (ty + 1) * patch_um,
                node_idx=sel, n_nodes=int(sel.size),
                tumor_frac=float(row.get("tumor_frac", 0.0)),
                immune_frac=float(row.get("immune_frac", 0.0)),
                type_fracs=type_fracs,
                interface_score=float(row.get("comp_epi", 0.0)),
            )
            patches.append(p)
            menv_of[p.patch_id()] = name
    return patches, lab, menv_of


def write_menv_json(
    out_dir: os.PathLike,
    menv_of_patch_id: Dict[str, str],
    patch_dir_names: Optional[Dict[str, str]] = None,
    filename: str = "menv_of_patch.json",
) -> Path:
    """
    Write the microenvironment map dcg.py reads with --menv_of_patch_file.

    dcg.py keys it by ``patch_dir.name``, so ``patch_dir_names`` maps each
    patch_id to the directory real_data.py actually created. dcg.py raises when a
    patch id is missing, so only directories that exist should be passed in.
    """
    out = {}
    for pid, menv in menv_of_patch_id.items():
        key = (patch_dir_names or {}).get(pid, pid)
        out[key] = menv
    p = Path(out_dir) / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True),
                 encoding="utf-8")
    print("[patch_cohort] %d patches across %d microenvironments -> %s"
          % (len(out), len(set(out.values())), p))
    return p


def describe_cohort(patches: Sequence[PatchSpec], menv_of: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for p in patches:
        r = {"patch_id": p.patch_id(), "menv": menv_of.get(p.patch_id(), "?"),
             "n_nodes": p.n_nodes}
        r.update({("frac_%s" % k): round(v, 3) for k, v in p.type_fracs.items()})
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    import argparse
    try:
        from . import io_spatial
    except ImportError:
        import io_spatial                     # type: ignore

    ap = argparse.ArgumentParser(
        description="Inspect microenvironments and pick a stratified patch cohort.")
    ap.add_argument("--path", required=True, help="dataset raw dir")
    ap.add_argument("--platform", choices=["xenium", "visium_hd"], default=None)
    ap.add_argument("--bin-um", type=int, default=8)
    ap.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM)
    ap.add_argument("--panels", choices=sorted(PANEL_SETS), default="default")
    ap.add_argument("--min-nodes", type=int, default=150)
    ap.add_argument("--per-menv", type=int, default=3)
    ap.add_argument("--drop-mixed", action="store_true")
    ap.add_argument("--out", default=None, help="write the cohort table and JSON here")
    a = ap.parse_args(argv)

    kw = {"bin_um": a.bin_um} if a.platform == "visium_hd" else {}
    sd = io_spatial.load(a.path, platform=a.platform, **kw)
    print(io_spatial.describe(sd))

    labels, used = assign_cell_types(sd, panels=PANEL_SETS[a.panels])
    _, tiles = select_interface_patches(sd, patch_um=a.patch_um, labels=labels,
                                        min_nodes=0, tumor_frac_min=0.0,
                                        immune_frac_min=0.0, top_n=None)
    print("\nmarkers used per type:")
    for t, ms in used.items():
        print("  %-11s %s" % (t, ", ".join(ms) if ms else "(none found)"))

    print("\ntiles per microenvironment at each min_nodes:")
    print(summarise_thresholds(tiles).to_string(index=False))

    patches, lab, menv_of = select_cohort(
        sd, patch_um=a.patch_um, panels=PANEL_SETS[a.panels], labels=labels,
        min_nodes=a.min_nodes, per_menv=a.per_menv, drop_mixed=a.drop_mixed)
    print("\ncohort: %d patches, %d microenvironments (min_nodes=%d, per_menv=%d)"
          % (len(patches), len(set(menv_of.values())), a.min_nodes, a.per_menv))
    desc = describe_cohort(patches, menv_of)
    if len(desc):
        cols = ["patch_id", "menv", "n_nodes"]
        print(desc[cols].to_string(index=False))

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        lab.to_csv(out / "tiles_microenvironment.csv", index=False)
        desc.to_csv(out / "cohort_patches.csv", index=False)
        write_menv_json(out, menv_of)
        print("[patch_cohort] tables written to %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
