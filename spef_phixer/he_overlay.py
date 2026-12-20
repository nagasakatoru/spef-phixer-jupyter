#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
he_overlay.py -- Crop the post-Xenium H&E for a patch and render triplet paths on it.

The Xenium outs bundle ships the post-Xenium brightfield H&E as an extra OME-TIFF
(e.g. ``C94_2xenium.ome.tif``) together with an affine written by Xenium Explorer
(e.g. ``H&E_C94_2_imagealignment.csv``).  That affine relates H&E *pixels* to
Xenium *pixels*; node coordinates in SpeF-Phixer are Xenium *microns*.  This module
chains the two conversions, crops the H&E for a patch bounding box, and hands the
crop to ``scrna.render_bundle_overlay``.

Coordinate chain
----------------
    micron --(1/pixel_size)--> xenium px --(alignment)--> H&E px (full res)
           --(1/downsample)--> H&E px at pyramid level L
           --(minus crop origin)--> crop-local px

``render_bundle_overlay`` shifts x/y by ``patch_width//2`` when ``patch_width`` is
given (that path is for WSI tile grids), so this module always passes
``patch_width=None`` and feeds already-converted crop-local pixels.

Alignment direction
-------------------
The CSV carries no header saying which way it maps.  ``direction="auto"`` (the
default) tries both and keeps the one whose implied H&E resolution is plausible
(0.05-5.0 micron per pixel).  Pass ``he2xen`` or ``xen2he`` to force it.

CLI
---
Run on results that already exist, without re-running the pipeline::

    python3.10 he_overlay.py \
        --xenium-dir /disk5/xenium_data/.../C94_2 \
        --he-image   /disk5/xenium_data/.../C94_2/C94_2xenium.ome.tif \
        --alignment  "/disk5/xenium_data/.../C94_2/H&E_C94_2_imagealignment.csv" \
        --result-dir /disk5/results/C94_2_smoke/patch_00_C94_2_x006_y013 \
        --top 12
"""
from __future__ import annotations

__version__ = "1.1.2"

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:                      # package import
    from . import scrna
except ImportError:       # script mode
    import scrna          # type: ignore


# --------------------------------------------------------------------------- #
# metadata / alignment
# --------------------------------------------------------------------------- #
def read_pixel_size(xenium_dir: os.PathLike) -> float:
    """Microns per Xenium pixel, from experiment.xenium."""
    p = Path(xenium_dir) / "experiment.xenium"
    if not p.exists():
        raise FileNotFoundError("experiment.xenium not found in %s" % xenium_dir)
    meta = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
    for key in ("pixel_size", "pixel_size_um", "um_per_pixel"):
        if key in meta:
            return float(meta[key])
    raise KeyError("pixel_size not present in %s (keys: %s)" % (p, sorted(meta)))


def load_alignment(csv_path: os.PathLike) -> np.ndarray:
    """Read the Xenium Explorer image-alignment CSV as a 3x3 affine."""
    raw = Path(csv_path).read_text(encoding="utf-8", errors="ignore")
    vals = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [t.strip() for t in line.replace("\t", ",").split(",") if t.strip()]
        try:
            row = [float(t) for t in parts]
        except ValueError:          # header line
            continue
        vals.append(row)
    arr = np.asarray(vals, dtype=np.float64)
    if arr.shape == (3, 3):
        return arr
    if arr.shape == (2, 3):         # affine without the homogeneous row
        return np.vstack([arr, [0.0, 0.0, 1.0]])
    if arr.size == 9:
        return arr.reshape(3, 3)
    if arr.size == 6:
        return np.vstack([arr.reshape(2, 3), [0.0, 0.0, 1.0]])
    raise ValueError("unexpected alignment shape %s in %s" % (arr.shape, csv_path))


def _scale_of(M: np.ndarray) -> float:
    """Isotropic scale implied by the 2x2 block."""
    return float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


def build_um_to_he(
    align: np.ndarray,
    pixel_size: float,
    direction: str = "auto",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Affine mapping Xenium microns -> full-resolution H&E pixels.

    Returns (3x3 matrix, info dict).  ``info["direction"]`` records which reading
    was used and ``info["um_per_he_px"]`` the implied H&E resolution.
    """
    to_xen_px = np.diag([1.0 / pixel_size, 1.0 / pixel_size, 1.0])

    cand: Dict[str, np.ndarray] = {}
    # CSV maps H&E px -> Xenium px, so invert it to go the other way.
    try:
        cand["he2xen"] = np.linalg.inv(align) @ to_xen_px
    except np.linalg.LinAlgError:
        pass
    # CSV already maps Xenium px -> H&E px.
    cand["xen2he"] = align @ to_xen_px

    def um_per_px(M: np.ndarray) -> float:
        s = _scale_of(M)                      # H&E px per micron
        return float("inf") if s <= 0 else 1.0 / s

    if direction != "auto":
        if direction not in cand:
            raise ValueError("direction must be auto, he2xen or xen2he")
        M = cand[direction]
        return M, {"direction": direction, "um_per_he_px": um_per_px(M),
                   "auto": False}

    plausible = {k: um_per_px(M) for k, M in cand.items()
                 if 0.05 <= um_per_px(M) <= 5.0}
    if not plausible:
        got = {k: round(um_per_px(M), 6) for k, M in cand.items()}
        raise ValueError(
            "neither alignment direction gives a plausible H&E resolution "
            "(micron per pixel): %s -- pass --he-direction explicitly" % got)
    best = min(plausible, key=lambda k: abs(np.log(plausible[k] / 0.25)))
    return cand[best], {"direction": best, "um_per_he_px": plausible[best],
                        "auto": True, "candidates":
                        {k: round(um_per_px(M), 6) for k, M in cand.items()}}


def candidate_um_to_he(align: np.ndarray, pixel_size: float) -> Dict[str, np.ndarray]:
    """Both readings of the alignment CSV, as micron -> H&E pixel affines."""
    to_xen_px = np.diag([1.0 / pixel_size, 1.0 / pixel_size, 1.0])
    cand: Dict[str, np.ndarray] = {}
    try:
        cand["he2xen"] = np.linalg.inv(align) @ to_xen_px
    except np.linalg.LinAlgError:
        pass
    cand["xen2he"] = align @ to_xen_px
    return cand


def apply_affine(M: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to an (N,2) array."""
    xy = np.asarray(xy, dtype=np.float64)
    h = np.hstack([xy, np.ones((xy.shape[0], 1))])
    out = h @ M.T
    w = out[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1.0, w)
    return out[:, :2] / w


# --------------------------------------------------------------------------- #
# pyramid-aware cropping
# --------------------------------------------------------------------------- #
def _open_level(he_path: os.PathLike, level: int):
    """Return (reader, shape_yx, downsample) for a pyramid level."""
    import tifffile

    tf = tifffile.TiffFile(str(he_path))
    series = tf.series[0]
    levels = list(getattr(series, "levels", []) or [series])
    level = max(0, min(level, len(levels) - 1))
    lv = levels[level]

    def yx(shape, axes):
        ai = {a: i for i, a in enumerate(axes)}
        return shape[ai["Y"]], shape[ai["X"]]

    h0, w0 = yx(levels[0].shape, levels[0].axes)
    h, w = yx(lv.shape, lv.axes)
    down = float(h0) / float(h)
    return tf, lv, (h, w), down, level


def _read_region(lv, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Read a sub-region, preferring a lazy zarr view over a full decode."""
    axes = lv.axes
    try:
        import zarr
        z = zarr.open(lv.aszarr(), mode="r")
        if axes.startswith("YX"):
            a = z[y0:y1, x0:x1]
        elif axes.startswith("SYX") or axes.startswith("CYX"):
            a = np.moveaxis(np.asarray(z[:, y0:y1, x0:x1]), 0, -1)
        else:
            a = np.asarray(z)[y0:y1, x0:x1]
    except Exception:
        full = lv.asarray()
        if axes.startswith("SYX") or axes.startswith("CYX"):
            full = np.moveaxis(full, 0, -1)
        a = full[y0:y1, x0:x1]
    return np.asarray(a)


def _to_rgb_u8(a: np.ndarray) -> np.ndarray:
    a = np.squeeze(a)
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        a = np.zeros_like(a) if hi <= lo else (a - lo) / (hi - lo) * 255.0
        a = a.astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    elif a.ndim == 3 and a.shape[-1] >= 3:
        a = a[..., :3]
    elif a.ndim == 3 and a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return a


def dataset_extent_um(xenium_dir: os.PathLike) -> Optional[Tuple[float, float, float, float]]:
    """Bounding box of every cell centroid, in microns, from cells.parquet."""
    d = Path(xenium_dir)
    for name in ("cells.parquet", "cells.csv.gz"):
        p = d / name
        if not p.exists():
            continue
        try:
            if p.suffix == ".parquet":
                df = pd.read_parquet(p, columns=["x_centroid", "y_centroid"])
            else:
                df = pd.read_csv(p, usecols=["x_centroid", "y_centroid"])
            return (float(df["x_centroid"].min()), float(df["x_centroid"].max()),
                    float(df["y_centroid"].min()), float(df["y_centroid"].max()))
        except Exception:
            continue
    return None


def choose_direction(
    he_path: os.PathLike,
    bbox_um: Tuple[float, float, float, float],
    align: np.ndarray,
    pixel_size: float,
    level: int = 0,
    full_extent_um: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[str, np.ndarray, Dict[str, object]]:
    """
    Pick the alignment reading that actually registers the H&E to the Xenium run.

    Scale alone is ambiguous and a single patch can land inside the image under
    either reading, so the decisive test is global: the whole Xenium field,
    transformed into H&E pixels, has to match the H&E image dimensions, because
    both imaged the same section.  ``full_extent_um`` supplies that field; without
    it the function falls back to patch containment plus scale plausibility.
    """
    cand = candidate_um_to_he(align, pixel_size)
    tf, lv, (H, W), down, level = _open_level(he_path, level)
    tf.close()

    def box(M, bb):
        x0, x1, y0, y1 = bb
        c = apply_affine(M, np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]],
                                     dtype=np.float64)) / down
        return (float(c[:, 0].min()), float(c[:, 0].max()),
                float(c[:, 1].min()), float(c[:, 1].max()))

    report: Dict[str, object] = {}
    best, best_score = None, -1.0
    for name, M in cand.items():
        bx0, bx1, by0, by1 = box(M, bbox_um)
        area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        ox = max(0.0, min(W, bx1) - max(0.0, bx0))
        oy = max(0.0, min(H, by1) - max(0.0, by0))
        inside = (ox * oy / area) if area > 0 else 0.0

        um_px = (1.0 / _scale_of(M)) if _scale_of(M) > 0 else float("inf")
        ok_scale = 1.0 if 0.05 <= um_px <= 5.0 else 0.01

        fit = None
        if full_extent_um is not None:
            fx0, fx1, fy0, fy1 = box(M, full_extent_um)
            fw, fh = max(1e-9, fx1 - fx0), max(1e-9, fy1 - fy0)
            fit = min(fw / W, W / fw) * min(fh / H, H / fh)

        score = inside * ok_scale * (fit if fit is not None else 1.0)
        report[name] = {"um_per_he_px": round(um_px, 6),
                        "inside_frac": round(inside, 4),
                        "extent_fit": (round(fit, 4) if fit is not None else None),
                        "bbox_px": (round(bx0), round(by0), round(bx1), round(by1))}
        if score > best_score:
            best, best_score = name, score

    if best is None or best_score <= 0.0:
        raise ValueError(
            "no alignment direction places the patch on the H&E "
            "(level %d is %dx%d px). Detail: %s" % (level, W, H, report))
    info = {"direction": best, "auto": True, "candidates": report,
            "um_per_he_px": report[best]["um_per_he_px"],
            "inside_frac": report[best]["inside_frac"],
            "extent_fit": report[best]["extent_fit"]}
    return best, cand[best], info


def crop_patch(
    he_path: os.PathLike,
    bbox_um: Tuple[float, float, float, float],
    M_um_to_he: np.ndarray,
    level: int = 0,
    pad_um: float = 0.0,
):
    """
    Crop the H&E for a patch bounding box given in Xenium microns.

    Returns (PIL.Image RGB, affine mapping micron -> crop-local pixels, info).
    """
    from PIL import Image

    x0, x1, y0, y1 = bbox_um
    x0, x1 = x0 - pad_um, x1 + pad_um
    y0, y1 = y0 - pad_um, y1 + pad_um

    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    he = apply_affine(M_um_to_he, corners)

    tf, lv, (H, W), down, level = _open_level(he_path, level)
    try:
        hx, hy = he[:, 0] / down, he[:, 1] / down
        px0 = int(np.floor(hx.min())); px1 = int(np.ceil(hx.max()))
        py0 = int(np.floor(hy.min())); py1 = int(np.ceil(hy.max()))
        cx0, cx1 = max(0, px0), min(W, px1)
        cy0, cy1 = max(0, py0), min(H, py1)
        if cx1 <= cx0 or cy1 <= cy0:
            raise ValueError(
                "patch maps outside the H&E (level %d, %dx%d px; wanted "
                "x %d..%d, y %d..%d). The alignment direction is probably wrong."
                % (level, W, H, px0, px1, py0, py1))
        arr = _read_region(lv, cy0, cy1, cx0, cx1)
    finally:
        tf.close()

    img = Image.fromarray(_to_rgb_u8(arr), mode="RGB")

    # micron -> crop-local pixels
    S = np.diag([1.0 / down, 1.0 / down, 1.0])
    T = np.array([[1.0, 0.0, -cx0], [0.0, 1.0, -cy0], [0.0, 0.0, 1.0]])
    A = T @ S @ M_um_to_he

    info = {"level": level, "downsample": down, "crop_px": (cx0, cy0, cx1, cy1),
            "size": img.size, "level_shape": (H, W)}
    return img, A, info


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def render_triplet_on_he(
    df_cells: pd.DataFrame,
    triplet: Tuple[str, str, str],
    img,
    A_um_to_crop: np.ndarray,
    out_png: os.PathLike,
    mode: str = "mediated",
    params: Optional[dict] = None,
) -> bool:
    """Draw one triplet bundle on a cropped H&E. Returns True on success."""
    X, Y, Z = triplet
    need = ["gene_%s" % g for g in (X, Y, Z)]
    if any(c not in df_cells.columns for c in need) or \
       any(c not in df_cells.columns for c in ("x", "y")):
        return False

    xy = apply_affine(A_um_to_crop,
                      df_cells[["x", "y"]].to_numpy(dtype=np.float64))
    d = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "gene_X": pd.to_numeric(df_cells[need[0]], errors="coerce").to_numpy(),
        "gene_Y": pd.to_numeric(df_cells[need[1]], errors="coerce").to_numpy(),
        "gene_Z": pd.to_numeric(df_cells[need[2]], errors="coerce").to_numpy(),
    })

    p = {"bundle_mode": mode, "compute_only": False, "stream_enable": False}
    if params:
        p.update(params)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    try:
        # patch_width stays None: coordinates are already crop-local pixels.
        return bool(scrna.render_bundle_overlay(
            img, d, ("gene_X", "gene_Y", "gene_Z"), str(out_png),
            params=p, use_field_columns=False, patch_width=None))
    except Exception as e:                       # rendering is best-effort
        print("[he_overlay][WARN] %s: %s" % (Path(out_png).name, e))
        return False


def overlay_patch_results(
    xenium_dir: os.PathLike,
    he_image: os.PathLike,
    alignment: os.PathLike,
    result_dir: os.PathLike,
    bbox_um: Optional[Tuple[float, float, float, float]] = None,
    top: int = 12,
    level: int = 0,
    direction: str = "auto",
    pad_um: float = 0.0,
    out_dir: Optional[os.PathLike] = None,
) -> int:
    """
    Render the top GAM triplets of one finished patch onto its H&E crop.
    Returns the number of PNGs written.
    """
    result_dir = Path(result_dir)
    phi = result_dir / "phi_reports"
    cells_csv = phi / "representative_mapped_cells.csv"
    gam_csv = phi / "consensus_triplets_gam.csv"
    if not cells_csv.exists():
        raise FileNotFoundError(cells_csv)
    if not gam_csv.exists():
        raise FileNotFoundError(gam_csv)

    df_cells = pd.read_csv(cells_csv)
    gam = pd.read_csv(gam_csv)

    if bbox_um is None:                       # recover it from the cell coordinates
        bbox_um = (float(df_cells["x"].min()), float(df_cells["x"].max()),
                   float(df_cells["y"].min()), float(df_cells["y"].max()))
        print("[he_overlay] bbox from cells: x %.1f..%.1f  y %.1f..%.1f um" % bbox_um)

    ps = read_pixel_size(xenium_dir)
    align = load_alignment(alignment)
    if direction == "auto":
        _, M, info = choose_direction(he_image, bbox_um, align, ps, level=level,
                                      full_extent_um=dataset_extent_um(xenium_dir))
    else:
        M, info = build_um_to_he(align, ps, direction)
    print("[he_overlay] pixel_size=%.4f um/px | direction=%s%s | H&E %.4f um/px"
          % (ps, info["direction"], " (auto)" if info.get("auto") else "",
             info["um_per_he_px"]))
    if info.get("candidates"):
        print("[he_overlay] candidates: %s" % info["candidates"])

    img, A, cinfo = crop_patch(he_image, bbox_um, M, level=level, pad_um=pad_um)
    print("[he_overlay] crop level=%d downsample=%.1f size=%s"
          % (cinfo["level"], cinfo["downsample"], cinfo["size"]))

    out_dir = Path(out_dir) if out_dir else (result_dir / "overlays_he")
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(out_dir / "_patch_he.png")

    sort_col = next((c for c in ("pi", "support", "score") if c in gam.columns), None)
    if sort_col:
        gam = gam.sort_values(sort_col, ascending=False)

    rel_col = next((c for c in ("relation", "mode", "verdict", "call")
                    if c in gam.columns), None)
    n = 0
    for _, r in gam.head(int(top) * 3).iterrows():
        if n >= top:
            break
        try:
            X, Y, Z = str(r["X"]), str(r["Y"]), str(r["Z"])
        except KeyError:
            break
        rel = str(r[rel_col]).lower() if rel_col else "mediated"
        mode = "converged" if "converg" in rel else "mediated"
        out_png = out_dir / ("%03d_%s_%s_%s_%s.png" % (n, mode, X, Y, Z))
        if render_triplet_on_he(df_cells, (X, Y, Z), img, A, out_png, mode=mode):
            n += 1
    print("[he_overlay] wrote %d overlays -> %s" % (n, out_dir))
    return n


# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Crop the post-Xenium H&E for a patch and draw triplet paths.")
    ap.add_argument("--xenium-dir", required=True, help="Xenium outs dir (has experiment.xenium)")
    ap.add_argument("--he-image", required=True, help="post-Xenium H&E OME-TIFF")
    ap.add_argument("--alignment", required=True, help="*_imagealignment.csv")
    ap.add_argument("--result-dir", required=True, help="patch_XX_* directory produced by real_data.py")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--level", type=int, default=0, help="pyramid level (0 = full resolution)")
    ap.add_argument("--direction", choices=["auto", "he2xen", "xen2he"], default="auto")
    ap.add_argument("--pad-um", type=float, default=0.0)
    ap.add_argument("--bbox-um", nargs=4, type=float, default=None,
                    metavar=("X0", "X1", "Y0", "Y1"))
    a = ap.parse_args(argv)

    overlay_patch_results(
        xenium_dir=a.xenium_dir, he_image=a.he_image, alignment=a.alignment,
        result_dir=a.result_dir, bbox_um=tuple(a.bbox_um) if a.bbox_um else None,
        top=a.top, level=a.level, direction=a.direction, pad_um=a.pad_um,
        out_dir=a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
