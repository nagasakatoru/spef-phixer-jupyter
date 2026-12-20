# -*- coding: utf-8 -*-
"""
spef_phixer.real_data
======================

Experiment **A**: run the SpeF-Phixer core (inverse-square fields -> signed
phi-mixing -> directed triplets -> bootstrap consensus -> GAM -> PDR) directly
on measured public spatial data (Xenium / Visium HD), **bypassing** the
scRNA-seq -> WSI probabilistic mapping and the cell augmentation. This isolates
and validates everything *downstream* of the (unvalidated) mapping step, which
is exactly what Reviewer #1 asked for.

Flow
----
    SpatialData  (io_spatial.load)
      -> interface patches      (patch_select.select_interface_patches)
      -> per patch: df_aug-equivalent frame (real expression, no augmentation)
      -> scrna.scrna_mapping_bootstrap(precomputed_aug_df=frame, ...)
      -> consensus triplets (+ optional GAM)
      -> aggregate across patches / datasets

This module only orchestrates; the statistics live in the unchanged core.
"""


from __future__ import annotations

__version__ = "1.2.0"

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from scipy.stats import fisher_exact
except Exception:
    fisher_exact = None

try:
    from . import scrna
    from .io_spatial import SpatialData, load, describe
    from .patch_select import (
        select_interface_patches, assign_cell_types, patch_to_dataframe,
        PatchSpec, DEFAULT_PATCH_UM,
    )
except ImportError:  # script mode
    import scrna  # type: ignore
    from io_spatial import SpatialData, load, describe  # type: ignore
    from patch_select import (  # type: ignore
        select_interface_patches, assign_cell_types, patch_to_dataframe,
        PatchSpec, DEFAULT_PATCH_UM,
    )


def load_anchor_genes(spec: Optional[str]) -> Optional[List[str]]:
    """
    Resolve --anchors, which takes either a file or a comma-separated list.

    The file format is the one _load_anchor_genes_from_model_dir already reads --
    one gene per line -- extended with '#' comments and blank lines so a panel can
    carry the reasoning behind it. Genes a dataset lacks are dropped later, with a
    warning, so one file can be reused across panels.
    """
    if not spec:
        return None
    p = Path(spec)
    if p.exists():
        genes = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                genes.extend(g.strip().upper() for g in line.split(",") if g.strip())
        src = str(p)
    else:
        genes = [g.strip().upper() for g in str(spec).split(",") if g.strip()]
        src = "command line"
    seen, out = set(), []
    for g in genes:                      # keep order, drop repeats
        if g not in seen:
            seen.add(g); out.append(g)
    if not out:
        raise ValueError("--anchors resolved to no genes (from %s)" % src)
    print("[real_data] %d anchor genes from %s" % (len(out), src))
    return out


try:                                   # optional: microenvironment-stratified cohorts
    from . import patch_cohort
except ImportError:                    # script mode
    try:
        import patch_cohort            # type: ignore
    except Exception:
        patch_cohort = None            # type: ignore
except Exception:
    patch_cohort = None                # type: ignore

try:                                   # optional: post-Xenium H&E overlays
    from . import he_overlay
except ImportError:                    # script mode
    try:
        import he_overlay              # type: ignore
    except Exception:
        he_overlay = None              # type: ignore
except Exception:
    he_overlay = None                  # type: ignore

# CRC anchors present across the 10x colon/CRC panels (missing ones auto-dropped
# inside the core against the genes actually present in each dataset).
DEFAULT_ANCHORS = [
    "EPCAM", "KRT8", "CDX2", "CEACAM5",           # tumor / epithelial
    "CD8A", "CD8B", "GZMB", "ITGAE", "CD69",      # cytotoxic / Trm
    "MS4A1", "CD68", "CD163", "LYZ",              # B / myeloid
    "COL1A1", "PDGFRB", "ACTA2", "VWF",           # stroma / endothelial
]


def _trip_overlay_df(df_expr: pd.DataFrame, X: str, Y: str, Z: str) -> Optional[pd.DataFrame]:
    cols = df_expr.columns
    if any(("gene_%s" % g) not in cols for g in (X, Y, Z)):
        return None
    return pd.DataFrame({
        "x": pd.to_numeric(df_expr["x"], errors="coerce").to_numpy(),
        "y": pd.to_numeric(df_expr["y"], errors="coerce").to_numpy(),
        "gene_X": pd.to_numeric(df_expr["gene_%s" % X], errors="coerce").to_numpy(),
        "gene_Y": pd.to_numeric(df_expr["gene_%s" % Y], errors="coerce").to_numpy(),
        "gene_Z": pd.to_numeric(df_expr["gene_%s" % Z], errors="coerce").to_numpy(),
    })


def _draw_ok(df_expr, X, Y, Z, mode, patch_width, relations=None):
    """True if a non-empty bundle can be traced for this triplet (no rendering)."""
    d = _trip_overlay_df(df_expr, X, Y, Z)
    if d is None:
        return False
    params = {"bundle_mode": mode, "compute_only": True, "stream_enable": False,
              "max_paths": 24}   # success = >=1 path; small cap keeps PDR fast
    if relations:
        params["relations"] = relations
    try:
        return bool(scrna.render_bundle_overlay(
            None, d, ("gene_X", "gene_Y", "gene_Z"), out_png=None,
            params=params, use_field_columns=False, patch_width=patch_width))
    except Exception:
        return False


def compute_pdr(
    df_expr: pd.DataFrame,
    gam_df: pd.DataFrame,
    *,
    patch_width: Optional[float] = None,
    seed: int = 12345,
    max_per_mode: int = 300,
    out_csv: Optional[str] = None,
) -> Dict[str, object]:
    """
    Path-drawing rate (PDR): real vs random-null triplets, without rendering.

    For each mode (mediated / converged), count how many real triplets vs
    count-matched random null triplets yield a non-empty traced bundle, and test
    the difference with Fisher's exact test -- the manuscript's Table 3/4 metric,
    computed here on real data with image rendering skipped.
    """
    rng = np.random.default_rng(seed)
    gene_pool = [c[len("gene_"):] for c in df_expr.columns if c.startswith("gene_")]
    gp_set = set(gene_pool)

    def _mode_lists(col_a, col_b):
        real = []
        for _, r in gam_df.iterrows():
            if int(r.get(col_a, 0)) == 1 and int(r.get(col_b, 0)) == 0:
                X, Y, Z = str(r["X"]), str(r["Y"]), str(r["Z"])
                if {X, Y, Z} <= gp_set:
                    real.append((X, Y, Z))
        return real

    real_by_mode = {"mediated": _mode_lists("mediated", "converged"),
                    "converged": _mode_lists("converged", "mediated")}
    real_set = set(real_by_mode["mediated"]) | set(real_by_mode["converged"])

    def _sample_null(n):
        out = []
        tries = 0
        while len(out) < n and tries < n * 50 + 100:
            tries += 1
            t = tuple(rng.choice(gene_pool, size=3, replace=False))
            if len(set(t)) == 3 and t not in real_set:
                out.append(t)
        return out

    rows = []
    for mode in ("mediated", "converged"):
        real = real_by_mode[mode]
        n_real_all = len(real)
        if not real:
            # emit an explicit zero row so downstream columns are never missing
            rows.append({
                "mode": mode, "real_total_all": 0,
                "real_drawn": 0, "real_total": 0, "real_pdr": float("nan"),
                "null_drawn": 0, "null_total": 0, "null_pdr": float("nan"),
                "odds_ratio": float("nan"), "fisher_p": float("nan"),
            })
            continue
        if max_per_mode and n_real_all > max_per_mode:
            sel = rng.choice(n_real_all, size=max_per_mode, replace=False)
            real = [real[i] for i in sel]
        null = _sample_null(len(real))
        real_draw = sum(_draw_ok(df_expr, X, Y, Z, mode, patch_width) for (X, Y, Z) in real)
        null_draw = sum(_draw_ok(df_expr, X, Y, Z, mode, patch_width) for (X, Y, Z) in null)
        r_tot, n_tot = len(real), len(null)
        odds, p = (float("nan"), float("nan"))
        if fisher_exact is not None and n_tot > 0:
            table = [[real_draw, r_tot - real_draw], [null_draw, n_tot - null_draw]]
            try:
                odds, p = fisher_exact(table, alternative="two-sided")
            except Exception:
                pass
        rows.append({
            "mode": mode,
            "real_total_all": n_real_all,
            "real_drawn": real_draw, "real_total": r_tot,
            "real_pdr": real_draw / r_tot if r_tot else float("nan"),
            "null_drawn": null_draw, "null_total": n_tot,
            "null_pdr": null_draw / n_tot if n_tot else float("nan"),
            "odds_ratio": odds, "fisher_p": p,
        })

    pdr_df = pd.DataFrame(rows)
    if out_csv and len(pdr_df):
        pdr_df.to_csv(out_csv, index=False)
    return {"pdr_table": pdr_df}


def run_patch(
    sd: SpatialData,
    patch: PatchSpec,
    work_dir: os.PathLike,
    *,
    genes: Optional[Sequence[str]] = None,
    anchor_genes: Optional[Sequence[str]] = None,
    B: int = 200,
    tau_consensus: float = 0.60,
    neighbor_topk: int = 20,
    path_score_threshold: float = 0.20,
    w_asym: float = 0.7,
    field_k: int = 30,
    spatial_knn: int = 16,
    n_jobs: int = 1,
    run_gam: bool = True,
    max_overlays_total: int = 0,
    seed_master: int = 20251031,
    field_kernel: str = "inverse_square",
    field_kernel_param: Optional[float] = None,
    pdr: bool = True,
    pdr_max_per_mode: int = 300,
) -> Dict[str, object]:
    """Run the core on one patch (real expression). Returns the core result dict."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    df = patch_to_dataframe(sd, patch, genes=genes)   # x,y,pred,prob,gene_*

    result = scrna.scrna_mapping_bootstrap(
        img=None,
        df_all_classes=df,                 # satisfies x,y,pred,prob checks
        width=int(np.ceil(patch.x1 - patch.x0)),
        height=int(np.ceil(patch.y1 - patch.y0)),
        Lev={},                            # no label remap in real-data mode
        MODEL_DIR=None,                    # not used when precomputed_aug_df given
        MARKING_LIST=None,
        um_per_pixel=1.0,                  # coordinates are already in microns
        w=int(np.ceil(patch.x1 - patch.x0)),
        v=int(np.ceil(patch.y1 - patch.y0)),
        work_dir=str(work),
        precomputed_aug_df=df,             # <<< real-data bypass
        anchor_genes=list(anchor_genes) if anchor_genes else DEFAULT_ANCHORS,
        B=B,
        seed_master=seed_master,
        tau_consensus=tau_consensus,
        neighbor_topk=neighbor_topk,
        path_score_threshold=path_score_threshold,
        w_asym=w_asym,
        field_k=field_k,
        spatial_knn=spatial_knn,
        n_jobs=n_jobs,
        max_overlays_total=max_overlays_total,
        max_overlays_per_anchor=0,
        field_kernel=field_kernel,
        field_kernel_param=field_kernel_param,
    )

    if run_gam:
        df_expr = result.get("rep_cells")
        df_trip = result.get("triplets")
        if df_expr is not None and df_trip is not None and len(df_trip) > 0:
            try:
                phi_dir = work / "phi_reports"
                phi_dir.mkdir(parents=True, exist_ok=True)
                gam_df = scrna.run_gam_on_consensus_triplets(
                    df_expr=df_expr,
                    df_consensus_triplets=df_trip,
                    gene_prefix="gene_",
                    anchor_gene_for_orientation="EPCAM",
                    filter_top={"col": "pi", "min": tau_consensus},
                    lam=1.0, n_splines=8, B=20, K=40, rng=42,
                    p_thresh=0.05, dAIC_thresh=2.0, support_thresh=0.6,
                    out_csv=str(phi_dir / "consensus_triplets_gam.csv"),
                    work_dir=str(work), img=None, patch_width=None,
                )
                result["gam"] = gam_df
            except Exception as e:  # GAM is optional; keep the consensus result
                print("[real_data][GAM][WARN] %s" % e)

    # ---- PDR (path drawing rate): real vs null, no image rendering ----
    if pdr:
        df_expr = result.get("rep_cells")
        gam_df = result.get("gam")
        if df_expr is not None and gam_df is not None and len(gam_df) > 0:
            try:
                pdr_out = compute_pdr(
                    df_expr, gam_df,
                    patch_width=(patch.x1 - patch.x0),
                    max_per_mode=pdr_max_per_mode,
                    out_csv=str(work / "phi_reports" / "pdr_summary.csv"),
                )
                result["pdr_table"] = pdr_out["pdr_table"]
                if len(pdr_out["pdr_table"]):
                    print("[real_data][PDR]\n" + pdr_out["pdr_table"].to_string(index=False))
            except Exception as e:
                print("[real_data][PDR][WARN] %s" % e)
    return result


def run_dataset(
    raw_dir: os.PathLike,
    out_dir: os.PathLike,
    *,
    platform: Optional[str] = None,
    bin_um: int = 8,
    patch_um: float = DEFAULT_PATCH_UM,
    top_n: int = 8,
    min_nodes: int = 150,
    tumor_frac_min: float = 0.20,
    immune_frac_min: float = 0.10,
    rank_by: str = "interface",
    genes: Optional[Sequence[str]] = None,
    anchor_genes: Optional[Sequence[str]] = None,
    B: int = 200,
    n_jobs: int = 1,
    run_gam: bool = True,
    pdr: bool = True,
    pdr_max_per_mode: int = 300,
    resume: bool = False,
    dataset_id: Optional[str] = None,
    he_image: Optional[os.PathLike] = None,
    he_alignment: Optional[os.PathLike] = None,
    he_direction: str = "auto",
    he_level: Optional[int] = None,
    he_top: int = 12,
    he_pad_um: float = 0.0,
    he_target_um_per_px: Optional[float] = None,
    he_desaturate: Optional[float] = None,
    he_clear: bool = True,
    select: str = "interface",
    per_menv: int = 3,
    panels_name: str = "default",
    drop_mixed: bool = False,
) -> Dict[str, object]:
    """
    Select interface patches for one dataset and run the core on each.
    Writes per-patch outputs plus aggregate tables under out_dir. Returns a
    summary dict.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    load_kw = {"bin_um": bin_um} if (platform == "visium_hd") else {}
    sd = load(raw_dir, platform=platform, dataset_id=dataset_id, **load_kw)
    print(describe(sd))

    menv_of_patch: Dict[str, str] = {}
    if select == "cohort":
        if patch_cohort is None:
            raise RuntimeError("--select cohort needs patch_cohort, which is not importable")
        panels = patch_cohort.PANEL_SETS[panels_name]
        labels, used = assign_cell_types(sd, panels=panels)
        patches, tiles, menv_of_patch = patch_cohort.select_cohort(
            sd, patch_um=patch_um, panels=panels, labels=labels,
            min_nodes=min_nodes, per_menv=per_menv, drop_mixed=drop_mixed)
        _, plain = select_interface_patches(
            sd, patch_um=patch_um, labels=labels, min_nodes=0,
            tumor_frac_min=0.0, immune_frac_min=0.0, top_n=None)
        print("\ntiles per microenvironment at each min_nodes:")
        print(patch_cohort.summarise_thresholds(plain).to_string(index=False))
        print("[real_data] %s: %d patches across %d microenvironments"
              % (sd.meta["dataset_id"], len(patches), len(set(menv_of_patch.values()))))
    else:
        labels, used = assign_cell_types(sd)
        patches, tiles = select_interface_patches(
            sd, patch_um=patch_um, labels=labels, min_nodes=min_nodes,
            tumor_frac_min=tumor_frac_min, immune_frac_min=immune_frac_min,
            top_n=top_n, rank_by=rank_by,
        )
        print("[real_data] %s: %d interface patches selected"
              % (sd.meta["dataset_id"], len(patches)))
    tiles.to_csv(out / "tiles_composition.csv", index=False)
    _write_patch_table(patches, out / "selected_patches.csv",
                       menv_of_patch or None)
    dir_name_of: Dict[str, str] = {}

    all_triplets = []
    all_pdr = []
    all_pdr_tables = []
    for i, p in enumerate(patches):
        wdir = out / ("patch_%02d_%s" % (i, p.patch_id()))
        done_csv = wdir / "phi_reports" / "consensus_triplets.csv"
        if resume and done_csv.exists():
            # already computed: load consensus (+ PDR) from disk for aggregation
            print("\n[real_data] === patch %d/%d  %s -> resume (already done) ==="
                  % (i + 1, len(patches), p.patch_id()))
            try:
                t = pd.read_csv(done_csv)
                if len(t):
                    t.insert(0, "patch_id", p.patch_id()); all_triplets.append(t)
                dir_name_of[p.patch_id()] = wdir.name
                ps = wdir / "phi_reports" / "pdr_summary.csv"
                if ps.exists():
                    pt = pd.read_csv(ps); pt.insert(0, "patch_id", p.patch_id())
                    all_pdr_tables.append(pt)
            except Exception as e:
                print("[real_data][resume][WARN] %s -> %s" % (p.patch_id(), e))
            continue

        print("\n[real_data] === patch %d/%d  %s (n=%d) ==="
              % (i + 1, len(patches), p.patch_id(), p.n_nodes))
        try:
            res = run_patch(sd, p, wdir, genes=genes, anchor_genes=anchor_genes,
                            B=B, n_jobs=n_jobs, run_gam=run_gam,
                            pdr=pdr, pdr_max_per_mode=pdr_max_per_mode)
        except Exception as e:
            print("[real_data][patch][ERROR] %s -> %s" % (p.patch_id(), e))
            continue
        dir_name_of[p.patch_id()] = wdir.name

        if he_image and he_alignment:
            if he_overlay is None:
                print("[real_data][he_overlay][WARN] module unavailable; skipping")
            else:
                try:
                    kw = dict(xenium_dir=raw_dir, he_image=he_image,
                              alignment=he_alignment, result_dir=wdir,
                              bbox_um=(p.x0, p.x1, p.y0, p.y1),
                              top=he_top, level=he_level,
                              direction=he_direction, pad_um=he_pad_um,
                              clear=he_clear)
                    if he_target_um_per_px is not None:
                        kw["target_um_per_px"] = he_target_um_per_px
                    if he_desaturate is not None:
                        kw["desaturate_amount"] = he_desaturate
                    he_overlay.overlay_patch_results(**kw)
                except Exception as e:
                    print("[real_data][he_overlay][WARN] %s -> %s"
                          % (p.patch_id(), e))

        trip = res.get("triplets")
        if trip is not None and len(trip) > 0:
            t = trip.copy()
            t.insert(0, "patch_id", p.patch_id())
            all_triplets.append(t)
        pdr_row = _extract_pdr(res)
        if pdr_row is not None:
            pdr_row["patch_id"] = p.patch_id()
            all_pdr.append(pdr_row)
        pdr_tab = res.get("pdr_table")
        if pdr_tab is not None and len(pdr_tab):
            pt = pdr_tab.copy()
            pt.insert(0, "patch_id", p.patch_id())
            all_pdr_tables.append(pt)

    if menv_of_patch and patch_cohort is not None:
        # dcg.py keys the map by patch_dir.name and raises on a missing id, so
        # only directories that actually produced output are written.
        present = {pid: m for pid, m in menv_of_patch.items() if pid in dir_name_of}
        if present:
            patch_cohort.write_menv_json(out, present, dir_name_of)
        missing = sorted(set(menv_of_patch) - set(present))
        if missing:
            print("[real_data][WARN] %d patches produced no output and are omitted "
                  "from menv_of_patch.json: %s" % (len(missing), missing[:3]))

    summary = {
        "dataset_id": sd.meta["dataset_id"],
        "platform": sd.meta["platform"],
        "n_nodes_total": sd.n_nodes,
        "n_genes": sd.n_genes,
        "n_patches_selected": len(patches),
        "n_patches_with_triplets": len(all_triplets),
    }
    if all_triplets:
        cat = pd.concat(all_triplets, ignore_index=True)
        cat.to_csv(out / "consensus_triplets_all_patches.csv", index=False)
        summary["n_consensus_triplets_total"] = int(len(cat))
    if all_pdr:
        pd.DataFrame(all_pdr).to_csv(out / "pdr_all_patches.csv", index=False)
    if all_pdr_tables:
        pdr_cat = pd.concat(all_pdr_tables, ignore_index=True)
        pdr_cat.to_csv(out / "pdr_by_patch.csv", index=False)
        pooled = _pool_pdr(pdr_cat)
        pooled.to_csv(out / "pdr_pooled.csv", index=False)
        summary["pdr_pooled"] = pooled.to_dict(orient="records")
        print("\n[real_data] pooled PDR:\n" + pooled.to_string(index=False))
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n[real_data] summary:", json.dumps(summary, ensure_ascii=False))
    return summary


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _pool_pdr(pdr_cat: pd.DataFrame) -> pd.DataFrame:
    """Pool per-patch PDR counts by mode and recompute an overall Fisher test."""
    rows = []
    for mode, g in pdr_cat.groupby("mode"):
        rd, rt = int(g["real_drawn"].sum()), int(g["real_total"].sum())
        nd, nt = int(g["null_drawn"].sum()), int(g["null_total"].sum())
        odds, p = (float("nan"), float("nan"))
        if fisher_exact is not None and rt > 0 and nt > 0:
            try:
                odds, p = fisher_exact([[rd, rt - rd], [nd, nt - nd]], alternative="two-sided")
            except Exception:
                pass
        rows.append({
            "mode": mode,
            "real_drawn": rd, "real_total": rt, "real_pdr": rd / rt if rt else float("nan"),
            "null_drawn": nd, "null_total": nt, "null_pdr": nd / nt if nt else float("nan"),
            "odds_ratio": odds, "fisher_p": p,
        })
    return pd.DataFrame(rows)


def _write_patch_table(patches: List[PatchSpec], path: Path,
                       menv_of_patch: Optional[Dict[str, str]] = None) -> None:
    rows = []
    for p in patches:
        row = {
            "patch_id": p.patch_id(), "ix": p.ix, "iy": p.iy,
            "x0_um": p.x0, "y0_um": p.y0, "x1_um": p.x1, "y1_um": p.y1,
            "n_nodes": p.n_nodes, "tumor_frac": p.tumor_frac,
            "immune_frac": p.immune_frac, "interface_score": p.interface_score,
        }
        if menv_of_patch is not None:        # present only for --select cohort
            row["menv"] = menv_of_patch.get(p.patch_id(), "")
        row.update({("frac_%s" % k): v for k, v in p.type_fracs.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _extract_pdr(result: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Pull path-drawing-rate numbers out of the core result if present."""
    for key in ("pdr", "path_drawing_rate", "pdr_summary"):
        v = result.get(key)
        if isinstance(v, dict):
            return dict(v)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Experiment A: run SpeF-Phixer on real spatial data (mapping bypassed).")
    p.add_argument("--path", required=True, help="dataset raw dir")
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--platform", choices=["xenium", "visium_hd"], default=None)
    p.add_argument("--bin-um", type=int, default=8)
    p.add_argument("--patch-um", type=float, default=DEFAULT_PATCH_UM)
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--min-nodes", type=int, default=150)
    p.add_argument("--tumor-frac-min", type=float, default=0.20)
    p.add_argument("--immune-frac-min", type=float, default=0.10)
    p.add_argument("--B", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--no-gam", action="store_true")
    p.add_argument("--no-pdr", action="store_true")
    p.add_argument("--pdr-max-per-mode", type=int, default=300)
    p.add_argument("--resume", action="store_true",
                   help="skip patches already computed; compute only missing ones, then aggregate all")
    p.add_argument("--dataset-id", default=None)
    p.add_argument("--select", choices=["interface", "cohort"], default="interface",
                   help="interface: rank tiles by the tumour-immune interface "
                        "(default). cohort: stratify by microenvironment and take "
                        "--per-menv from each, for a cross-patch model like dcg.py")
    p.add_argument("--per-menv", type=int, default=3,
                   help="patches per microenvironment with --select cohort")
    p.add_argument("--panels", default="default",
                   help="cell-type panels for selection: default, or liver to add "
                        "a hepatocyte type (--select cohort only)")
    p.add_argument("--drop-mixed", action="store_true",
                   help="skip the catch-all 'mixed' microenvironment")
    p.add_argument("--anchors", default=None,
                   help="anchor genes: a file (one per line, '#' comments) or a "
                        "comma-separated list. Defaults to the colorectal panel "
                        "in DEFAULT_ANCHORS, which carries no hepatocyte marker; "
                        "see config/anchors_liver_biliary.txt for liver work")
    p.add_argument("--he-image", default=None,
                   help="post-Xenium H&E OME-TIFF; enables H&E overlays")
    p.add_argument("--he-alignment", default=None,
                   help="the *_imagealignment.csv that goes with --he-image")
    p.add_argument("--he-direction", choices=["auto", "he2xen", "xen2he"],
                   default="auto", help="how to read the alignment matrix")
    p.add_argument("--he-level", type=int, default=None,
                   help="H&E pyramid level; picked from the resolutions when omitted")
    p.add_argument("--he-target-um-per-px", type=float, default=None,
                   help="H&E output resolution (default: the manuscript 0.183 um/px grid)")
    p.add_argument("--he-desaturate", type=float, default=None,
                   help="drain colour from the H&E behind the overlays: 0 keeps it "
                        "as scanned, 1 is plain grey (default 0.7)")
    p.add_argument("--he-no-clear", action="store_true",
                   help="keep H&E overlays from earlier runs instead of clearing")
    p.add_argument("--he-top", type=int, default=12, help="overlays per patch")
    p.add_argument("--he-pad-um", type=float, default=0.0,
                   help="margin added around the patch before cropping")
    args = p.parse_args(argv)

    run_dataset(
        args.path, args.out, anchor_genes=load_anchor_genes(args.anchors),
        platform=args.platform, bin_um=args.bin_um,
        patch_um=args.patch_um, top_n=args.top_n, min_nodes=args.min_nodes,
        tumor_frac_min=args.tumor_frac_min, immune_frac_min=args.immune_frac_min,
        B=args.B, n_jobs=args.n_jobs, run_gam=not args.no_gam,
        pdr=not args.no_pdr, pdr_max_per_mode=args.pdr_max_per_mode,
        resume=args.resume, dataset_id=args.dataset_id,
        he_image=args.he_image, he_alignment=args.he_alignment,
        he_direction=args.he_direction, he_level=args.he_level,
        he_top=args.he_top, he_pad_um=args.he_pad_um,
        he_target_um_per_px=args.he_target_um_per_px,
        he_desaturate=args.he_desaturate,
        he_clear=not args.he_no_clear,
        select=args.select, per_menv=args.per_menv,
        panels_name=args.panels, drop_mixed=args.drop_mixed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
