#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
he_overlay.py -- Crop the post-Xenium H&E for a patch and render triplet paths on it.

A Xenium run that was re-stained after imaging ships the brightfield H&E as an
extra OME-TIFF beside the standard ``morphology*.ome.tif`` files, together with an
affine written by Xenium Explorer (``*_imagealignment.csv``).  That affine relates
H&E *pixels* to Xenium *pixels*; node coordinates in SpeF-Phixer are Xenium
*microns*.  This module resamples the H&E onto the manuscript's pixel grid
(0.183 micron per pixel, the 802 px x 0.183 um patch of patch_select) and hands the
result to ``scrna.render_bundle_overlay``.

Resampling
----------
The source resolution is read from the OME metadata (``PhysicalSizeX``), with the
TIFF resolution tags and then the alignment matrix as fallbacks.  The pyramid level
is chosen automatically as the coarsest level that is still at least as fine as the
target, so the warp downsamples where it can and never upsamples more than it must.

Crop and resample happen in a single affine, so reflection, rotation and scale are
applied once.  The output grid is axis-aligned in Xenium microns, which means render
coordinates are just ``(micron - origin) / target``; no matrix is needed downstream.

Alignment direction
-------------------
The CSV does not record which way it maps.  ``direction="auto"`` (the default)
transforms the whole Xenium field under both readings and keeps the one whose
footprint matches the H&E dimensions.  Pass ``he2xen`` or ``xen2he`` to force it.

The overlay background is desaturated by default.  ``render_bundle_overlay``
composites the three genes' expression additively into R, G and B, and a pink H&E
leaves the red channel no headroom, so gene X disappears while Y and Z read fine.
``--desaturate`` controls how much colour is drained; ``_patch_he.png`` is always
written as scanned.

Output layout mirrors the core pipeline: ``overlays/mediated/{X}_{Y}_{Z}.png``,
``overlays/converged/{X}_{Y}_{Z}.png``, and copies of database-backed triplets in
``overlays/both_true/``.  Those three directories are cleared before writing, so
runs with different parameters do not pile up.

CLI
---
    python3 he_overlay.py \
        --xenium-dir /path/to/outs \
        --he-image   /path/to/outs/SAMPLExenium.ome.tif \
        --alignment  "/path/to/outs/H&E_SAMPLE_imagealignment.csv" \
        --result-dir /path/to/results/patch_00_SAMPLE_x006_y013
"""
from __future__ import annotations

__version__ = "1.2.2"

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:                      # package import
    from . import scrna
except ImportError:       # script mode
    import scrna          # type: ignore

# Manuscript pixel grid: 802 px x 0.183 um/px == DEFAULT_PATCH_UM (146.766 um).
TARGET_UM_PER_PX = 0.183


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
            vals.append([float(t) for t in parts])
        except ValueError:          # header line
            continue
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


def similarity_report(M: np.ndarray) -> Dict[str, float]:
    """
    How close the 2x2 block is to a similarity (rotation/reflection + one scale).

    Distances survive resampling only up to a single factor when it is one, so a
    large shear or axis anisotropy here means the spatial fields would be distorted.
    """
    A = np.asarray(M, dtype=np.float64)[:2, :2]
    n0, n1 = float(np.linalg.norm(A[:, 0])), float(np.linalg.norm(A[:, 1]))
    denom = max(n0, n1, 1e-12)
    return {"scale": _scale_of(M),
            "anisotropy": abs(n0 - n1) / denom,
            "shear": abs(float(A[:, 0] @ A[:, 1])) / (denom * denom),
            "reflected": float(np.linalg.det(A)) < 0.0}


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


# --------------------------------------------------------------------------- #
# pyramid / resolution
# --------------------------------------------------------------------------- #
def _levels(he_path: os.PathLike):
    """Open the H&E and return (TiffFile, [level series], [(h, w) per level])."""
    import tifffile

    tf = tifffile.TiffFile(str(he_path))
    series = tf.series[0]
    levels = list(getattr(series, "levels", []) or [series])

    shapes = []
    for lv in levels:
        ai = {a: i for i, a in enumerate(lv.axes)}
        shapes.append((lv.shape[ai["Y"]], lv.shape[ai["X"]]))
    return tf, levels, shapes


def read_he_resolution(he_path: os.PathLike) -> Tuple[Optional[float], str]:
    """
    Microns per pixel of the full-resolution H&E, and where the number came from.

    Prefers the OME ``PhysicalSizeX``; falls back to the TIFF resolution tags.
    Returns (None, "unavailable") when neither is present.
    """
    import tifffile

    with tifffile.TiffFile(str(he_path)) as tf:
        ome = tf.ome_metadata or ""
        m = re.search(r'PhysicalSizeX\s*=\s*"([0-9.eE+-]+)"', ome)
        if m:
            val = float(m.group(1))
            unit = re.search(r'PhysicalSizeXUnit\s*=\s*"([^"]+)"', ome)
            u = unit.group(1) if unit else "\u00b5m"
            factor = {"\u00b5m": 1.0, "um": 1.0, "micron": 1.0,
                      "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}.get(u, 1.0)
            if val > 0:
                return val * factor, "OME PhysicalSizeX"

        page = tf.pages[0]
        xres = page.tags.get("XResolution")
        unit_tag = page.tags.get("ResolutionUnit")
        if xres is not None and xres.value and xres.value[0]:
            num, den = xres.value
            per_unit = float(num) / float(den)          # pixels per unit
            unit_name = str(getattr(unit_tag, "value", "")).upper()
            if per_unit > 0:
                if "CENTIMETER" in unit_name:
                    return 1e4 / per_unit, "TIFF XResolution (cm)"
                if "INCH" in unit_name:
                    return 25400.0 / per_unit, "TIFF XResolution (inch)"
    return None, "unavailable"


def pick_level(level_um_per_px: Sequence[float], target_um_per_px: float) -> int:
    """
    Coarsest pyramid level that is still at least as fine as the target.

    Downsampling in the warp is cheap and clean; upsampling invents detail, so a
    level is only accepted when its resolution is finer than (or equal to) what the
    output grid needs.  Falls back to the finest level when none qualifies.
    """
    ok = [i for i, u in enumerate(level_um_per_px) if u <= target_um_per_px * 1.001]
    return max(ok) if ok else 0


# --------------------------------------------------------------------------- #
# direction
# --------------------------------------------------------------------------- #
def choose_direction(
    he_path: os.PathLike,
    bbox_um: Tuple[float, float, float, float],
    align: np.ndarray,
    pixel_size: float,
    full_extent_um: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[str, np.ndarray, Dict[str, object]]:
    """
    Pick the alignment reading that actually registers the H&E to the Xenium run.

    Scale alone is ambiguous and a single patch can land inside the image under
    either reading, so the decisive test is global: the whole Xenium field,
    transformed into H&E pixels, has to match the H&E dimensions, because both
    imaged the same section.
    """
    cand = candidate_um_to_he(align, pixel_size)
    tf, _levels_, shapes = _levels(he_path)
    tf.close()
    H, W = shapes[0]

    def box(M, bb):
        x0, x1, y0, y1 = bb
        c = apply_affine(M, np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]],
                                     dtype=np.float64))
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

        s = _scale_of(M)
        um_px = (1.0 / s) if s > 0 else float("inf")
        ok_scale = 1.0 if 0.05 <= um_px <= 5.0 else 0.01

        fit = None
        if full_extent_um is not None:
            fx0, fx1, fy0, fy1 = box(M, full_extent_um)
            fw, fh = max(1e-9, fx1 - fx0), max(1e-9, fy1 - fy0)
            fit = min(fw / W, W / fw) * min(fh / H, H / fh)

        score = inside * ok_scale * (fit if fit is not None else 1.0)
        report[name] = {"um_per_he_px": round(um_px, 6),
                        "inside_frac": round(inside, 4),
                        "extent_fit": (round(fit, 4) if fit is not None else None)}
        if score > best_score:
            best, best_score = name, score

    if best is None or best_score <= 0.0:
        raise ValueError("no alignment direction places the patch on the H&E "
                         "(full res %dx%d px). Detail: %s" % (W, H, report))
    info = {"direction": best, "candidates": report,
            "um_per_he_px": report[best]["um_per_he_px"],
            "extent_fit": report[best]["extent_fit"]}
    return best, cand[best], info


# --------------------------------------------------------------------------- #
# crop + resample in one affine
# --------------------------------------------------------------------------- #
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
    return np.ascontiguousarray(a)


def desaturate(img, amount: float = 0.7):
    """
    Pull an RGB image toward its luminance.

    The expression maps are composited additively into the R, G and B channels,
    so a pink H&E leaves the red channel (gene X) with no headroom while green and
    blue still read.  Draining the background's colour restores that headroom for
    all three.  ``amount`` is 0 for the image as scanned and 1 for plain grey;
    in between keeps enough eosin/haematoxylin contrast to recognise the tissue.
    """
    from PIL import Image

    a = float(np.clip(amount, 0.0, 1.0))
    if a <= 0.0:
        return img
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        return img
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])
    out = arr[..., :3] * (1.0 - a) + lum[..., None] * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def warp_patch(
    he_path: os.PathLike,
    bbox_um: Tuple[float, float, float, float],
    M_um_to_he: np.ndarray,
    target_um_per_px: float = TARGET_UM_PER_PX,
    level: Optional[int] = None,
    he_um_per_px: Optional[float] = None,
    pad_um: float = 0.0,
):
    """
    Resample the H&E for a patch onto an axis-aligned micron grid.

    Returns (PIL.Image RGB, (origin_x_um, origin_y_um), info).  A node at
    ``(x, y)`` microns sits at ``((x - origin_x) / target, (y - origin_y) / target)``
    pixels in the returned image.
    """
    import cv2
    from PIL import Image

    x0, x1, y0, y1 = bbox_um
    x0, x1 = x0 - pad_um, x1 + pad_um
    y0, y1 = y0 - pad_um, y1 + pad_um

    tf, levels, shapes = _levels(he_path)
    try:
        if he_um_per_px is None:
            he_um_per_px = 1.0 / max(_scale_of(M_um_to_he), 1e-12)
        downs = [shapes[0][0] / float(s[0]) for s in shapes]
        level_um = [he_um_per_px * d for d in downs]
        if level is None:
            level = pick_level(level_um, target_um_per_px)
        level = max(0, min(int(level), len(levels) - 1))
        lv, down = levels[level], downs[level]
        H, W = shapes[level]

        # output grid, axis-aligned in microns
        out_w = int(np.ceil((x1 - x0) / target_um_per_px))
        out_h = int(np.ceil((y1 - y0) / target_um_per_px))
        out_w, out_h = max(1, out_w), max(1, out_h)

        # output px -> micron -> H&E full-res px -> level px
        G = np.array([[target_um_per_px, 0.0, x0],
                      [0.0, target_um_per_px, y0],
                      [0.0, 0.0, 1.0]])
        S = np.diag([1.0 / down, 1.0 / down, 1.0])
        dst_to_src_full = S @ M_um_to_he @ G

        corners = apply_affine(dst_to_src_full,
                               np.array([[0, 0], [out_w, 0], [0, out_h], [out_w, out_h]],
                                        dtype=np.float64))
        cx0 = int(np.floor(corners[:, 0].min())) - 2
        cx1 = int(np.ceil(corners[:, 0].max())) + 2
        cy0 = int(np.floor(corners[:, 1].min())) - 2
        cy1 = int(np.ceil(corners[:, 1].max())) + 2
        rx0, rx1 = max(0, cx0), min(W, cx1)
        ry0, ry1 = max(0, cy0), min(H, cy1)
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(
                "patch maps outside the H&E (level %d is %dx%d px; wanted x %d..%d, "
                "y %d..%d). The alignment direction is probably wrong."
                % (level, W, H, cx0, cx1, cy0, cy1))

        src = _to_rgb_u8(_read_region(lv, ry0, ry1, rx0, rx1))
    finally:
        tf.close()

    T = np.array([[1.0, 0.0, -rx0], [0.0, 1.0, -ry0], [0.0, 0.0, 1.0]])
    A = (T @ dst_to_src_full)[:2, :]           # output px -> cropped source px

    # A maps output pixels to source pixels, so hand it over as an inverse map.
    warped = cv2.warpAffine(
        src, A.astype(np.float32), (out_w, out_h),
        flags=(cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP),
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    info = {"level": level, "level_um_per_px": round(level_um[level], 6),
            "he_um_per_px": round(float(he_um_per_px), 6),
            "target_um_per_px": target_um_per_px,
            "src_crop_px": (rx0, ry0, rx1, ry1), "size": (out_w, out_h)}
    return Image.fromarray(warped, mode="RGB"), (x0, y0), info


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def render_triplet_on_he(
    df_cells: pd.DataFrame,
    triplet: Tuple[str, str, str],
    img,
    origin_um: Tuple[float, float],
    target_um_per_px: float,
    out_png: os.PathLike,
    mode: str = "mediated",
    params: Optional[dict] = None,
) -> bool:
    """Draw one triplet bundle on the resampled H&E. Returns True on success."""
    X, Y, Z = triplet
    need = ["gene_%s" % g for g in (X, Y, Z)]
    if any(c not in df_cells.columns for c in need) or \
       any(c not in df_cells.columns for c in ("x", "y")):
        return False

    ox, oy = origin_um
    d = pd.DataFrame({
        "x": (df_cells["x"].to_numpy(dtype=float) - ox) / target_um_per_px,
        "y": (df_cells["y"].to_numpy(dtype=float) - oy) / target_um_per_px,
        "gene_X": pd.to_numeric(df_cells[need[0]], errors="coerce").to_numpy(),
        "gene_Y": pd.to_numeric(df_cells[need[1]], errors="coerce").to_numpy(),
        "gene_Z": pd.to_numeric(df_cells[need[2]], errors="coerce").to_numpy(),
    })

    # Only bundle_mode and compute_only are set here; everything else, streamlines
    # included, comes from scrna's PARAM defaults, which are tuned for the 802 px
    # manuscript grid this module resamples onto.
    p = {"bundle_mode": mode, "compute_only": False}
    if params:
        p.update(params)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    try:
        # patch_width stays None: coordinates are already output-grid pixels.
        return bool(scrna.render_bundle_overlay(
            img, d, ("gene_X", "gene_Y", "gene_Z"), str(out_png),
            params=p, use_field_columns=False, patch_width=None))
    except Exception as e:                       # rendering is best-effort
        print("[he_overlay][WARN] %s: %s" % (Path(out_png).name, e))
        return False


def nucleus_offset(
    img,
    pts_px: np.ndarray,
    um_per_px: float,
    margin_um: float = 7.0,
    near_um: float = 4.0,
    n_null: int = 5000,
    seed: int = 0,
) -> Dict[str, object]:
    """
    Measure how well the cell centroids sit on nuclei in the H&E.

    Haematoxylin stains nuclei dark, so registered centroids should fall closer
    to nuclei than arbitrary points in the same patch do. Nuclei are found as
    dark blobs against a local background, and the centroids are scored by the
    distance to the nearest one. The same score over random points gives the
    chance level: in dense tissue something dark is always nearby, so the raw
    distance means nothing without that comparison.

    Every length here is in micrometres and converted with ``um_per_px``. An
    earlier version searched a fixed +-10 px window, which at 0.183 um/px is
    1.8 um -- smaller than one nucleus -- so the window sat inside a single
    nucleus and measured texture rather than position.

    Note what this can and cannot separate. ``cells.parquet`` centroids are
    centroids of the *cell*, not the nucleus, so even perfect registration
    leaves a gap of a few micrometres in large or polarised cells. A distance
    near the chance level means the overlay is misregistered; a distance below
    it does not prove registration is exact, because the cell-to-nucleus offset
    is folded in.
    """
    import cv2

    g = np.asarray(img.convert("L"), dtype=np.float32)
    H, W = g.shape

    k = max(3, int(round(15.0 / float(um_per_px))))   # local background, ~15 um
    k += 1 - (k % 2)                                   # odd window for cv2.blur
    dark = cv2.blur(g, (k, k)) - g
    mask = cv2.morphologyEx((dark > 12.0).astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    if n_lab <= 1:
        return {"n": 0}
    area_um2 = stats[1:, cv2.CC_STAT_AREA].astype(float) * float(um_per_px) ** 2
    nuc = cent[1:][(area_um2 > 5.0) & (area_um2 < 200.0)]
    if len(nuc) == 0:
        return {"n": 0}

    m = float(margin_um) / float(um_per_px)

    def inside(p: np.ndarray) -> np.ndarray:
        return p[(p[:, 0] > m) & (p[:, 0] < W - m) & (p[:, 1] > m) & (p[:, 1] < H - m)]

    def nearest(p: np.ndarray):
        d = np.hypot(p[:, 0, None] - nuc[None, :, 0], p[:, 1, None] - nuc[None, :, 1])
        return d.min(axis=1), d.argmin(axis=1)

    P = inside(np.asarray(pts_px, dtype=float))
    if len(P) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    Q = inside(np.column_stack([rng.uniform(0, W, n_null), rng.uniform(0, H, n_null)]))

    dP, iP = nearest(P)
    dQ, _ = nearest(Q)
    v = nuc[iP] - P
    near = float(near_um) / float(um_per_px)
    return {"n": int(len(P)), "n_nuclei": int(len(nuc)),
            "median_um": float(np.median(dP)) * um_per_px,
            "null_um": float(np.median(dQ)) * um_per_px,
            "frac_near": float((dP < near).mean()),
            "frac_near_null": float((dQ < near).mean()),
            "median_dx_um": float(np.median(v[:, 0])) * um_per_px,
            "median_dy_um": float(np.median(v[:, 1])) * um_per_px,
            "near_um": float(near_um)}


def draw_cell_positions(img, pts_px: np.ndarray, radius: int = 3):
    """Mark every centroid on a copy of the image, for checking registration."""
    from PIL import ImageDraw

    out = img.copy()
    dr = ImageDraw.Draw(out, "RGBA")
    for px, py in np.asarray(pts_px, dtype=float):
        dr.ellipse([px - radius, py - radius, px + radius, py + radius],
                   outline=(0, 255, 255, 230), width=1)
        dr.point([(px, py)], fill=(255, 255, 0, 255))
    return out


def _clear_dir(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)


def _db_backed_keys(phi_dir: Path) -> set:
    """Triplets whose XY and YZ edges are both in RegNetwork."""
    p = phi_dir / "representative_triplets.csv"
    if not p.exists():
        return set()
    try:
        t = pd.read_csv(p)
    except Exception:
        return set()
    if not {"RegNetwork_XY", "RegNetwork_YZ", "X", "Y", "Z"} <= set(t.columns):
        return set()
    m = t["RegNetwork_XY"].fillna(False).astype(bool) & \
        t["RegNetwork_YZ"].fillna(False).astype(bool)
    sel = t.loc[m]
    return set(zip(sel["X"].astype(str).str.upper(),
                   sel["Y"].astype(str).str.upper(),
                   sel["Z"].astype(str).str.upper()))


def overlay_patch_results(
    xenium_dir: os.PathLike,
    he_image: os.PathLike,
    alignment: os.PathLike,
    result_dir: os.PathLike,
    bbox_um: Optional[Tuple[float, float, float, float]] = None,
    top: int = 12,
    level: Optional[int] = None,
    direction: str = "auto",
    pad_um: float = 0.0,
    target_um_per_px: float = TARGET_UM_PER_PX,
    desaturate_amount: float = 0.7,
    qc: bool = True,
    clear: bool = True,
) -> int:
    """
    Render the top GAM triplets of one finished patch onto its H&E.

    Writes overlays/mediated, overlays/converged and overlays/both_true under
    ``result_dir``, mirroring the layout the core pipeline uses.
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
        _, M, info = choose_direction(he_image, bbox_um, align, ps,
                                      full_extent_um=dataset_extent_um(xenium_dir))
    else:
        cand = candidate_um_to_he(align, ps)
        if direction not in cand:
            raise ValueError("direction must be auto, he2xen or xen2he")
        M = cand[direction]
        info = {"direction": direction, "candidates": None,
                "um_per_he_px": round(1.0 / max(_scale_of(M), 1e-12), 6)}

    sim = similarity_report(M)
    if sim["anisotropy"] > 0.01 or sim["shear"] > 0.01:
        print("[he_overlay][WARN] alignment is not a similarity "
              "(anisotropy=%.4f shear=%.4f): resampling will distort distances"
              % (sim["anisotropy"], sim["shear"]))

    declared, src = read_he_resolution(he_image)
    derived = 1.0 / max(_scale_of(M), 1e-12)
    print("[he_overlay] pixel_size=%.4f um/px | direction=%s | H&E %.4f um/px "
          "(from alignment)" % (ps, info["direction"], derived))
    if declared:
        delta = abs(declared / derived - 1.0) * 100.0
        print("[he_overlay] %s = %.6f um/px | difference %.2f%%" % (src, declared, delta))
        if delta > 5.0:
            print("[he_overlay][WARN] declared and derived resolutions disagree by "
                  "%.1f%%; using the alignment, which is what registers the images"
                  % delta)
    else:
        print("[he_overlay] source resolution unavailable; using the alignment only")
    if info.get("candidates"):
        print("[he_overlay] candidates: %s" % info["candidates"])

    img, origin, cinfo = warp_patch(he_image, bbox_um, M,
                                    target_um_per_px=target_um_per_px,
                                    level=level, he_um_per_px=declared or derived,
                                    pad_um=pad_um)
    print("[he_overlay] level=%d (%.4f um/px) -> %.4f um/px, size=%s%s"
          % (cinfo["level"], cinfo["level_um_per_px"], cinfo["target_um_per_px"],
             cinfo["size"], " [reflected]" if sim["reflected"] else ""))

    over = result_dir / "overlays"
    med_dir, con_dir, both_dir = over / "mediated", over / "converged", over / "both_true"
    if clear:
        for d in (med_dir, con_dir, both_dir):
            _clear_dir(d)
    else:
        for d in (med_dir, con_dir, both_dir):
            d.mkdir(parents=True, exist_ok=True)
    img.save(over / "_patch_he.png")          # as scanned, for reading the tissue
    bg = desaturate(img, desaturate_amount)
    if desaturate_amount > 0:
        print("[he_overlay] overlay background desaturated by %.2f" % desaturate_amount)

    ox, oy = origin
    pts = np.column_stack([
        (df_cells["x"].to_numpy(dtype=float) - ox) / target_um_per_px,
        (df_cells["y"].to_numpy(dtype=float) - oy) / target_um_per_px])
    if qc:
        draw_cell_positions(bg, pts).save(over / "_patch_cells.png")
        off = nucleus_offset(img, pts, target_um_per_px)
        if off.get("n"):
            # The fraction landing on a nucleus separates the cases better than
            # the median does: a patch shifted by one nuclear diameter still has
            # a median near the chance level, because something dark is always
            # nearby, but its hit rate drops below chance.
            ratio = off["frac_near"] / max(off["frac_near_null"], 1e-9)
            verdict = ("good" if ratio >= 2.0 else
                       "marginal" if ratio >= 1.2 else
                       "at chance -- check the alignment")
            print("[he_overlay] registration %s: %d cells vs %d nuclei | "
                  "on a nucleus within %.0f um: %.0f%% (chance %.0f%%) | "
                  "median distance %.2f um (chance %.2f um) | "
                  "systematic (dx, dy) = (%+.2f, %+.2f) um"
                  % (verdict, off["n"], off["n_nuclei"], off["near_um"],
                     100 * off["frac_near"], 100 * off["frac_near_null"],
                     off["median_um"], off["null_um"],
                     off["median_dx_um"], off["median_dy_um"]))

    db_keys = _db_backed_keys(phi)
    sort_col = next((c for c in ("pi", "support", "score") if c in gam.columns), None)
    if sort_col:
        gam = gam.sort_values(sort_col, ascending=False)

    n = n_both = 0
    for _, r in gam.iterrows():
        if n >= top:
            break
        if not {"X", "Y", "Z"} <= set(gam.columns):
            break
        X, Y, Z = str(r["X"]), str(r["Y"]), str(r["Z"])
        med = int(r.get("mediated", 0) or 0)
        con = int(r.get("converged", 0) or 0)
        if med == 1 and con == 0:
            mode, out_png = "mediated", med_dir / ("%s_%s_%s.png" % (X, Y, Z))
        elif con == 1 and med == 0:
            mode, out_png = "converged", con_dir / ("%s_%s_%s.png" % (X, Y, Z))
        else:
            continue                       # undetermined, or both set
        if render_triplet_on_he(df_cells, (X, Y, Z), bg, origin,
                                target_um_per_px, out_png, mode=mode):
            n += 1
            if (X.upper(), Y.upper(), Z.upper()) in db_keys:
                try:
                    shutil.copyfile(out_png, both_dir / out_png.name)
                    n_both += 1
                except Exception as e:
                    print("[he_overlay][WARN] copy to both_true failed: %s" % e)

    print("[he_overlay] wrote %d overlays -> %s" % (n, over))
    if n_both:
        print("[he_overlay] copied %d to both_true" % n_both)
    return n


# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Resample the post-Xenium H&E for a patch and draw triplet paths.")
    ap.add_argument("--xenium-dir", required=True, help="Xenium outs dir (has experiment.xenium)")
    ap.add_argument("--he-image", required=True, help="post-Xenium H&E OME-TIFF")
    ap.add_argument("--alignment", required=True, help="*_imagealignment.csv")
    ap.add_argument("--result-dir", required=True, help="patch_XX_* directory from real_data.py")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--level", type=int, default=None,
                    help="pyramid level; chosen from the resolutions when omitted")
    ap.add_argument("--target-um-per-px", type=float, default=TARGET_UM_PER_PX,
                    help="output resolution (default %.3f, the manuscript grid)" % TARGET_UM_PER_PX)
    ap.add_argument("--direction", choices=["auto", "he2xen", "xen2he"], default="auto")
    ap.add_argument("--pad-um", type=float, default=0.0)
    ap.add_argument("--no-qc", action="store_true",
                    help="skip _patch_cells.png and the registration measurement")
    ap.add_argument("--desaturate", type=float, default=0.7,
                    help="drain colour from the overlay background: 0 keeps the "
                         "H&E as scanned, 1 is plain grey (default 0.7). The "
                         "expression maps are additive in R/G/B, so a pink "
                         "background hides gene X")
    ap.add_argument("--no-clear", action="store_true",
                    help="keep overlays from earlier runs instead of clearing")
    ap.add_argument("--bbox-um", nargs=4, type=float, default=None,
                    metavar=("X0", "X1", "Y0", "Y1"))
    a = ap.parse_args(argv)

    overlay_patch_results(
        xenium_dir=a.xenium_dir, he_image=a.he_image, alignment=a.alignment,
        result_dir=a.result_dir, bbox_um=tuple(a.bbox_um) if a.bbox_um else None,
        top=a.top, level=a.level, direction=a.direction, pad_um=a.pad_um,
        target_um_per_px=a.target_um_per_px, desaturate_amount=a.desaturate,
        qc=not a.no_qc, clear=not a.no_clear)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
