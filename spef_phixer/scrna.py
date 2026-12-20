


##############################################################################
# sc-RNAseq mapping         # ver13.2
##############################################################################
from __future__ import annotations
from typing import Any, Dict, List, Tuple, Optional

import os, sys, itertools, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from itertools import combinations
from math import ceil
from typing import Callable, Dict, Tuple, List, Optional

from heapq import heappush, heappop
import itertools

import json

import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata
from PIL import Image

from typing import Optional, Dict, Any, List
from sklearn.decomposition import PCA

# --- NumPy 2.x compatibility shim for deprecated aliases ---
if not hasattr(np, "int"):
    np.int = int

from pygam import LinearGAM, s

import cv2

"""
SpeF-Phixer Core Module
=======================

Spatial transcriptomics analysis for causal gene triplet discovery.

This module implements:
- scRNA expression profile mapping onto spatial cells
- Bootstrap-based consensus triplet inference
- φ-mixing analysis for causal relationships
- GAM (Generalized Additive Model) classification
- Spatial overlay visualization

Main Functions
--------------
- scrna_mapping_bootstrap(): Complete pipeline with bootstrap consensus
- run_gam_on_consensus_triplets(): GAM analysis on consensus triplets
- render_bundle_overlay(): Generate spatial overlay visualizations

Version: 1.2.2

Changelog
---------
1.2.2 : Fixes the registration check added in 1.2.1, which did not work. It
        searched a fixed +-10 px window for the nearest dark pixel, but at
        0.183 um/px that is 1.8 um, smaller than one nucleus, so the window sat
        inside a single nucleus and measured texture rather than position; on a
        real patch its output was indistinguishable from random points. The
        check now finds nuclei as dark blobs against a local background and
        scores the centroids by the distance to the nearest one, against the
        same score over random points in the patch -- in dense tissue something
        dark is always close by, so the raw distance means nothing without that
        chance level. Every length is in micrometres and scaled by the grid, so
        no pixel constant can fall out of step with the resolution again. The
        verdict uses the fraction landing on a nucleus rather than the median,
        which a shift of one nuclear diameter barely moves. Verified against
        planted shifts: centroids on the nuclei score 0.76 um and 100% on a
        nucleus against a 26% chance level, a 1.83 um shift is recovered as
        1.83 um, and a 5.5 um shift falls below chance. --qc-search-px is gone.
1.2.1 : he_overlay writes _patch_cells.png, the patch with each cell centroid
        marked, and reports how well the centroids sit on nuclei. See 1.2.2 for
        the measurement, which 1.2.1 got wrong. --no-qc skips it.
1.2.0 : CHANGES RENDERED OUTPUT. color_X and color_Z were swapped: the
        expression overlay composited X into blue and Z into red, the reverse of
        the R/G/B mapping for X/Y/Z that the manuscript states and that the path
        colours assume (X->Y red and Y->Z blue take the two ends of that
        sequence). Figures produced before this version carry the old mapping
        and need regenerating; nothing else about them changes, and no computed
        result is affected -- these constants only reach the renderer. The
        comments in 1.1.9 described the old, wrong values accurately and are
        updated here.
1.1.9 : Comment fix only, no behaviour change: the path colours now name which
        edge they belong to (X->Y red, Y->Z blue) along with their differing
        alphas, which is why Y->Z reads darker in an overlay.
1.1.8 : H&E overlays draw streamlines again. he_overlay passed
        stream_enable=False, overriding the PARAM default of True, so the X->Y
        and Y->Z field flow was missing from every overlay it produced; the
        module now sets only bundle_mode and compute_only and leaves the rest to
        PARAM, whose stream settings are tuned for the 802 px grid it resamples
        onto. No change to results.
1.1.7 : selected_patches.csv carries a menv column under --select cohort, so the
        cohort's composition can be read without opening menv_of_patch.json
        beside it. The column is absent under --select interface, where there is
        no microenvironment to report. No change to results.
1.1.6 : Microenvironment-stratified patch cohorts, for handing a varied cohort
        to a cross-patch model (dcg.py) rather than many copies of the same
        kind of place. New companion module: patch_cohort, which labels every
        tile from the composition table select_interface_patches already
        returns -- epi/immune/stroma/parenchyma dominant, their interfaces, and
        a mixed catch-all -- by explicit thresholds rather than clustering, then
        takes --per-menv patches from each. Reached through real_data's
        --select cohort; --select interface stays the default and is unchanged.
        Writes menv_of_patch.json keyed by the patch directory name, which is
        the patch_id dcg.py derives from patch_dir.name, listing only patches
        that produced output since dcg.py raises on a missing id. --panels liver
        adds a hepatocyte type for selection without touching DEFAULT_PANELS.
        Each run reports tiles per microenvironment at several min_nodes, because
        a 0.0215 mm^2 tile cannot hold 150 hepatocytes and parenchyma needs a
        lower floor. No change to results.
1.1.5 : real_data gains --anchors, taking either a file (one gene per line, '#'
        comments, matching what _load_anchor_genes_from_model_dir reads) or a
        comma-separated list. Neighbour selection starts from the anchors, so a
        type without one is invisible to the triplet search, and the colorectal
        DEFAULT_ANCHORS carries no hepatocyte marker -- on a liver section that
        left normal parenchyma unanchored. Ships config/anchors_liver_biliary.txt,
        a 20-gene panel checked against the Xenium Human Multi-Tissue and Cancer
        panel with the liver add-on. The default is unchanged when the option is
        omitted.
1.1.4 : The H&E behind an overlay is desaturated before the paths are drawn.
        render_bundle_overlay composites the three genes' expression additively
        into R, G and B, so a pink H&E leaves the red channel no headroom and
        gene X is lost while Y and Z still read. he_overlay's --desaturate
        (default 0.7) drains colour from the background only; _patch_he.png is
        still written as scanned. No change to results.
1.1.3 : H&E overlays are resampled onto the manuscript pixel grid instead of
        being cropped at native resolution, and they now land in the standard
        overlays/{mediated,converged} layout with RegNetwork-backed copies in
        overlays/both_true, replacing the separate overlays_he directory those
        were written to in 1.1.2. The source resolution is read from the OME
        PhysicalSizeX (TIFF resolution tags, then the alignment matrix, as
        fallbacks) and decides which pyramid level to warp from, so the warp
        downsamples where it can. Crop and resample are one affine, so the
        output grid is axis-aligned in microns and render coordinates reduce to
        (micron - origin) / target. The alignment is checked for shear and axis
        anisotropy, since distances only survive a similarity transform up to a
        single factor. he_overlay clears the overlay directories it writes,
        matching the core pipeline, so parameter sweeps do not accumulate files.
        No change to results.
1.1.2 : Post-Xenium H&E overlays for the measured-expression path. real_data
        passed img=None into the renderer, so no overlay was ever drawn on
        real spatial data and multicolor_ihc raised on the missing image; the
        bundle renderer itself was unchanged, what was absent was a way to
        crop the H&E for a patch. New companion module: he_overlay, which
        chains micron -> Xenium pixel -> H&E pixel -> pyramid level ->
        crop-local pixel via pixel_size (experiment.xenium) and the Xenium
        Explorer *_imagealignment.csv, then calls render_bundle_overlay with
        patch_width=None on already-converted coordinates. The alignment CSV
        does not record its direction, so it is resolved by transforming the
        whole Xenium field and keeping the reading whose footprint matches the
        H&E dimensions. Packaging: pyarrow capped below 26 (26 requires
        numpy>=2.0, contradicting the numpy pin), tifffile added, unused
        statsmodels/networkx dropped, pygam unpinned from 0.8.0, and
        python_requires narrowed to >=3.10,<3.13. No change to results.
1.1.1 : Bugfix -- guard divide-by-zero in the bootstrap/DB-backing summary
        prints (consensus-edge %, DB-backed %, consensus-triplet %, and the
        DB-backing line) when a run yields zero consensus edges/triplets. This
        occurs for heavily degraded inputs (e.g. the experiment-D 'onehot'
        condition) and previously crashed the pipeline. No change to results
        for non-empty runs. compute_pdr now always emits a row per mode
        (mediated/converged), zero-filled when a mode has no triplets, so
        aggregated PDR columns are never missing. Companion module added:
        experiment_d.
1.1.0 : Real measured-expression mode for scrna_mapping_bootstrap
        (precomputed_aug_df / anchor_genes kwargs). When supplied, the
        scRNA-seq -> WSI probabilistic mapping and cell augmentation are
        bypassed so the core (fields -> signed phi-mixing -> directed triplets
        -> bootstrap consensus -> GAM -> PDR) runs directly on public spatial
        datasets (10x Xenium, 10x Visium HD). The manuscript path is unchanged
        when these kwargs are omitted. Companion modules: io_spatial,
        patch_select, real_data. Also adds a selectable spatial-decay kernel
        for field construction (field_kernel: inverse_square [default] | inverse
        | exp | gaussian | none) for spatial-kernel sensitivity analysis.
1.0.0 : Initial public release.
"""

# ===========================
# Utilities
# ===========================
def _rng(seed):
    return np.random.default_rng(seed)

def _softmax_temperature(p, tau=1.0, eps=1e-12):
    p = np.asarray(p, dtype=float)
    p = p / (np.sum(p) + eps)
    if tau != 1.0:
        z = np.exp(np.log(p + eps) / tau)
        p = z / (np.sum(z) + eps)
    return p

def _sample_one_label(prob_row_dict, flag_list, top_m=None, tau=1.0, epsilon=0.0, rng=None):
    # prob_row_dict: {"prob_labelA": 0.2, ...}
    labels = []
    probs = []
    for lbl in flag_list:
        key = f"prob_{lbl}"
        if key in prob_row_dict:
            labels.append(lbl)
            probs.append(float(prob_row_dict[key]))
    if len(labels) == 0:
        return None, 0.0
    p = np.asarray(probs, dtype=float)
    if np.all(p <= 0):
        p = np.ones_like(p) / len(p)
    # top-m
    if top_m is not None and top_m < len(p):
        idx = np.argsort(p)[::-1][:top_m]
        labels = [labels[i] for i in idx]
        p = p[idx]
    # Temperature
    p = _softmax_temperature(p, tau=max(tau, 1e-6))
    # Epsilon-greedy
    if epsilon > 0.0 and (rng.random() < epsilon):
        choice = rng.integers(0, len(labels))
    else:
        choice = rng.choice(len(labels), p=p / (np.sum(p) + 1e-12))
    return labels[choice], float(p[choice])

def _load_profiles(MODEL_DIR):
    base = Path(MODEL_DIR) / "ai_label_profiles"
    mean_df = pd.read_csv(base / "mean_expression_profiles.csv", index_col=0)
    std_df  = pd.read_csv(base / "std_expression_profiles.csv", index_col=0)
    # DataFrame: labels × genes
    assert (mean_df.index == std_df.index).all()
    assert (mean_df.columns == std_df.columns).all()
    return mean_df, std_df  # rows=labels, cols=genes

def _synthesize_expression_for_label(label, genes, mean_df, std_df, rng):
    # Pseudo single-cell: each gene ~ N(mean, std^2), clipped to >=0
    if label not in mean_df.index:
        return np.zeros(len(genes), dtype=float)
    m = mean_df.loc[label, genes].to_numpy(dtype=float, copy=True)
    s = std_df.loc[label, genes].to_numpy(dtype=float, copy=True)
    s = np.maximum(s, 1e-8)
    x = rng.normal(m, s)
    return np.clip(x, 0.0, None)

def _compute_inverse_square_field(xy, values, k=50, radius=None, eps=1e-6):
    # xy: (n,2), values: (n,) real number
    # With neighborhood constraint:  Σ v_j / (dist^2 + eps)
    tree = cKDTree(xy)
    n = xy.shape[0]
    field = np.zeros(n, dtype=float)
    if radius is not None:
        for i in range(n):
            idxs = tree.query_ball_point(xy[i], r=radius)
            if i in idxs:
                idxs.remove(i)
            if len(idxs) == 0:
                continue
            d2 = np.sum((xy[idxs] - xy[i])**2, axis=1) + eps
            field[i] = np.sum(values[idxs] / d2)
    else:
        # With k+1, self is included → exclude it
        d, idx = tree.query(xy, k=min(k+1, n), workers=-1)
        for i in range(n):
            neis = idx[i]
            dis2 = d[i]**2 + eps
            # Exclude self (distance 0)
            mask = neis != i
            neis = neis[mask]
            dis2 = dis2[mask]
            if len(neis) == 0:
                continue
            field[i] = np.sum(values[neis] / dis2)
    return field

def _equal_width_discretize_common(arrays, Q=10, qmin=0.01, qmax=0.99, jitter=1e-9, rng=None):
    # arrays: list of 1D arrays（with common rangediscretization）
    allv = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    lo = np.quantile(allv, qmin)
    hi = np.quantile(allv, qmax)
    if hi <= lo:
        lo, hi = float(np.min(allv)), float(np.max(allv) + 1e-9)
    bins = np.linspace(lo, hi, Q+1)
    out = []
    for a in arrays:
        x = np.asarray(a, dtype=float)
        if rng is not None and jitter > 0:
            x = x + rng.normal(0, jitter, size=x.shape)
        out.append(np.digitize(x, bins[1:-1], right=False).astype(int))
    return out, bins

def _phi_mixing_discrete(Xj, Xi):
    # Xi, Xj: discrete category（0..Q-1）
    # φ(Xj|Xi) = max_b 1/2 * sum_a |P(Xj=a|Xi=b) - P(Xj=a)|
    Xi = np.asarray(Xi, dtype=int)
    Xj = np.asarray(Xj, dtype=int)
    assert Xi.shape == Xj.shape
    Qi = int(np.max(Xi)) + 1
    Qj = int(np.max(Xj)) + 1
    n = Xi.size
    phi = 0.0
    # P(Xj=a)
    p_xj = np.bincount(Xj, minlength=Qj).astype(float)
    if n > 0:
        p_xj /= n
    for b in range(Qi):
        idx = (Xi == b)
        nb = int(np.sum(idx))
        if nb == 0:
            continue
        p_xj_cond = np.bincount(Xj[idx], minlength=Qj).astype(float) / nb
        diff = 0.5 * np.sum(np.abs(p_xj_cond - p_xj))
        if diff > phi:
            phi = float(diff)
    return phi

def _phi_matrix_triplet(Aq, Bq, Cq):
    genes = ["gene_A", "gene_B", "gene_C"]
    Qm = pd.DataFrame(0.0, index=genes, columns=genes)
    disc = {"gene_A": Aq, "gene_B": Bq, "gene_C": Cq}
    for i, j in itertools.permutations(range(3), 2):
        src = genes[i]; dst = genes[j]
        Qm.loc[dst, src] = _phi_mixing_discrete(disc[dst], disc[src])
    return Qm

def _edges_from_phi(phi_df, strategy="percentile", tau=0.02, perc=95, topk_per_source=None):
    edges = []
    gen = list(phi_df.index)
    for src in gen:
        row = phi_df.loc[:, src]
        if topk_per_source is not None:
            idx = np.argsort(row.values)[::-1][:topk_per_source]
            for j in idx:
                dst = row.index[j]
                if dst == src:
                    continue
                w = float(row.iloc[j])
                if w > 0:
                    edges.append((src, dst, w))
        elif strategy == "percentile":
            th = np.percentile(row.values, perc)
            for dst in gen:
                if dst == src:
                    continue
                w = float(row[dst])
                if w >= th and w >= tau:
                    edges.append((src, dst, w))
        else:
            for dst in gen:
                if dst == src:
                    continue
                w = float(row[dst])
                if w >= tau:
                    edges.append((src, dst, w))
    return edges

def _prune_phixer(edges, phi_df):
    keep = set((u, v) for u, v, _ in edges)
    W = {(u, v): float(phi_df.loc[v, u]) for u, v, _ in edges}
    nodes = list(phi_df.index)
    for i in nodes:
        for j in nodes:
            if j == i: continue
            for k in nodes:
                if k == i or k == j: continue
                if (i, k) in keep and (i, j) in keep and (j, k) in keep:
                    if W[(i, k)] <= min(W[(i, j)], W[(j, k)]):
                        keep.discard((i, k))
    return [(u, v, W[(u, v)]) for (u, v) in keep]

def _best_chain_score(phi_df, w_asym=0.7):
    """
    Given a DataFrame that summarizes pairwise φ-mixing and asymmetry for a
    triplet (A, B, C), evaluate all 3! permutations and select the most
    coherent directed chain a → b → c.

    For a candidate chain (a, b, c), the effective edge strengths are:
        score_AB = phi_BA + w_asym * asym_AB
        score_BC = phi_CB + w_asym * asym_BC

    where phi_BA and phi_CB are φ-mixing values in the "backward" direction
    (b|a and c|b), and asym_AB, asym_BC are the corresponding asymmetry scores.

    The chain score is defined as:
        chain_score = min(score_AB, score_BC)

    The function returns:
        best_score : float
            The maximum chain_score over all 3! permutations.
        best_chain : str
            A string label such as "A→B→C" indicating the best chain.
    """
    genes = list(phi_df.index)  # ['gene_A','gene_B','gene_C']
    best = None
    
    for perm in itertools.permutations(genes, 3):
        x, y, z = perm
        phi_yx = float(phi_df.loc[y, x])  # X→Y 
        phi_xy = float(phi_df.loc[x, y])  # Y→X 
        phi_zy = float(phi_df.loc[z, y])  # Y→Z 
        phi_yz = float(phi_df.loc[y, z])  # Z→Y 
        
        asym_xy = phi_yx - phi_xy  # the directionality of X→Y
        asym_yz = phi_zy - phi_yz  # the directionality of Y→Z
        
        # Link score = φ + weighted asymmetry
        score_xy = phi_yx + w_asym * asym_xy
        score_yz = phi_zy + w_asym * asym_yz
        
        # Chain score = the weakest link
        sc = min(score_xy, score_yz)
        
        if (best is None) or (sc > best[0]):
            best = (sc, perm)
    
    return best  # (score, (x, y, z))




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata
from PIL import Image
from pathlib import Path


# =========================================
# DEFAULT PARAMETERS
# =========================================
DEFAULT_PARAMS = {
    # generate path
    "knn_k": 20,
    "sigma_dist": 120.0,
    "seed_q": 0.58,
    "low_q": 0.58,
    "target_q": 0.70,
    "switch_q": 0.82,
    "max_paths": 1200,
    "max_steps": 240,
    
    # Top-m stochastic selection & allow slight non-increasing moves
    "top_m": 5,
    "tau_pow": 0.6,
    "epsilon_down": 0.00,
    "nonincreasing_budget": 8,        # Allows paths to wiggle locally but still escape toward a distant high-value region
    "repeats_per_seed": 8,
    
    # Converged-mode specific parameters
    "seed_q_converged": 0.52,
    "low_q_converged":  0.60,
    "target_q_converged": 0.66,
    "epsilon_down_converged": 0.00,
    "nonincreasing_budget_converged": 10,
    
    # KDE Edge Bundling
    "resample_step": 2.0,
    "stages": [
        {"sigma": 1.4, "iters": 18, "step": 0.9},
        {"sigma": 2.2, "iters": 18, "step": 0.8},
        {"sigma": 3.2, "iters": 18, "step": 0.7},
        {"sigma": 4.2, "iters": 18, "step": 0.6},
    ],
    "smooth_alpha": 0.2,
    
    # Rendering (path visualization)
    #"alpha": 0.60,
    "lw_base": 1.6,
    #"color_XY": (0.15, 0.5, 0.95, 0.95),        # Blue
    #"color_YZ": (0.95, 0.25, 0.25, 0.95),        # Red
    #"color_XY": (0.95, 0.25, 0.25, 0.95),        # Red
    #"color_YZ": (0.15, 0.5, 0.95, 0.95),        # Blue
    "color_XY": (0.95, 0.25, 0.25, 0.25),  # X->Y: red, alpha 0.25
    "color_YZ": (0.15, 0.5, 0.95, 0.40),   # Y->Z: blue, alpha 0.40 (reads darker)
    "alpha": 0.7,  # Default transparency (ignored when RGBA is given explicitly)
    "width_by_density": True,
    "density_sigma_render": 3.0,
    
     # Rendering of gene expression
    "show_expression": True,
    #"color_X": (0.95, 0.10, 0.95),  # Magenta
    #"color_Y": (0.95, 0.95, 0.10),  # Yellow
    #"color_Z": (0.10, 0.75, 0.95),  # Cyan
    # X/Y/Z composite into R/G/B, matching how the manuscript describes the
    # expression overlay, and matching the path colours (X->Y red, Y->Z blue)
    # which take the two ends of that sequence.
    "color_X": (0.95, 0.10, 0.05),  # Red
    "color_Y": (0.10, 0.95, 0.10),  # Green
    "color_Z": (0.05, 0.10, 0.95),  # Blue
    "expression_alpha": 0.85,       # Increased opacity (0.35 → 0.65 → 0.85)
    "expression_normalize_factor": 1.0,  # Newly added: Previously 2.0 → 1.5 → 1.0
    "expression_contrast_power": 0.8,    # Newly added: 0.8 gives slightly higher brightness
    "expression_threshold": 0.05,        # Lowered from 0.2 → 0.05
    "expression_grid_res": 4.0,          # Grid resolution
    "expression_sigma": 25.0,            # Blur strength (larger = smoother)
    
    # === Rendering method selection ===
    "expression_use_interpolation": False,  # False: Rasterize + blur only (recommended)
                                            # True: Legacy interpolation-based rendering
    
    # === Parameters for rasterization mode ===
    "expression_raster_radius": 4.0,    # Radius (px) used when placing each cell
                                        # Larger = smoother, smaller = sharper
    
    "expression_grid_res": 2.0,         # Grid resolution (used only for interpolation mode)
    "expression_display_threshold": 0.02,  # Display threshold; lowered from 0.01 → 0.02 to avoid dark halos
    
    # streamlines
    "stream_enable": True,
    "stream_use_fields": True,
    "stream_grid_res": 2.0,
    "stream_sigma_px": 6.0,
    "stream_density_XY": 1.1,
    "stream_density_YZ": 1.0,
    "stream_maxlength": 0.20,
    "stream_linewidth": 0.7,
    "stream_arrowsize": 1.2,
    }


# =========================================
# UTILS
# =========================================
def minmax01(a):
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo + 1e-12)

def dist_w(d, sigma):
    return np.exp(-0.5 * (d / max(sigma, 1e-6))**2)

def resample_polyline(P, step):
    if len(P) < 2:
        return P.copy()
    d = np.sqrt(np.sum(np.diff(P, axis=0)**2, axis=1))
    s = np.hstack([[0.0], np.cumsum(d)])
    if s[-1] < 1e-6:
        return P.copy()
    t = np.arange(0, s[-1], step)
    if t[-1] < s[-1]:
        t = np.hstack([t, s[-1]])
    x = np.interp(t, s, P[:,0])
    y = np.interp(t, s, P[:,1])
    return np.column_stack([x, y])

def laplacian_smooth(P, alpha):
    Q = P.copy()
    for i in range(1, len(P)-1):
        Q[i] = P[i] + alpha*(P[i-1] - 2*P[i] + P[i+1])
    return Q

def rasterize_points(Ps, W, H):
    D = np.zeros((H, W), float)
    for P in Ps:
        ix = np.clip(P[:,0].astype(int), 0, W-1)
        iy = np.clip(P[:,1].astype(int), 0, H-1)
        D[iy, ix] += 1.0
    return D

def advect_points_on_density(Ps, D, iters, step, sigma):
    from numpy import gradient
    den = gaussian_filter(D, sigma)
    gy, gx = gradient(den.astype(float))
    H, W = D.shape
    Ps_new = []
    for P in Ps:
        Q = P.copy().astype(float)
        for _ in range(iters):
            xi = np.clip(Q[:,0].astype(int), 0, W-1)
            yi = np.clip(Q[:,1].astype(int), 0, H-1)
            vx = gx[yi, xi]; vy = gy[yi, xi]
            n = np.sqrt(vx*vx + vy*vy) + 1e-8
            Q[:,0] = np.clip(Q[:,0] + step*(vx/n), 0, W-1)
            Q[:,1] = np.clip(Q[:,1] + step*(vy/n), 0, H-1)
        Ps_new.append(Q)
    return Ps_new




def multicolor_ihc(img, df_aug, work_dir, gene_list=None, w=64, v=32, out_path=None, 
                    color_sequence=None, return_image=False):
    """
    Construct a multicolor virtual IHC image by generating a potential field
    for each gene on a patch grid (w: patch size, v: stride, with offset = (w/2 - v/2)),
    expanding each field to full-pixel resolution with smoothing, performing
    color composition, masking with nuclei (white), and alpha-blending onto
    the original histology image.

    Parameters
    ----------
    img : PIL.Image.Image
    df_aug : pd.DataFrame
        Columns must include: x, y, gene_<SYMBOL> (assumes df_aug generated by scrna_mapping)
    gene_list : list[str] or None
        Example: ["EPCAM","CDX2","CD8A","MS4A1","ITGAE","CD68"]
    w : int
        Patch size used for AI classification
    v : int
        Grid interval used in classification (slide stride)
    out_path : str or None
        Output file path; if None, saved to WORK_DIR/virtual_multicolor_ihc_potential.png
        Ignored when return_image=True
    color_sequence : list of tuple or None
        List specifying the color for each gene, in the order of gene_list.
        Each tuple is (B, G, R) with float values in the range 0–1.
        If None, the default color table is used.
        Example: [(0.95, 0.10, 0.95), (0.95, 0.95, 0.10), (0.10, 0.75, 0.95)]
    return_image : bool
        If True, return the composite PIL.Image instead of saving to file.
        If False (default), save to file and return None.

    Returns
    -------
    PIL.Image.Image or None
        When return_image=True, returns the composite image (without legend).
        When return_image=False, returns None after saving the file.
    """
    """
    -----------------------------
    Configuration
    -----------------------------
    """
    #global WORK_DIR
    if gene_list is None:
        gene_list = ["EPCAM", "CDX2", "CD8A", "MS4A1", "ITGAE", "CD68"]
    if out_path is None:
        out_path = str(Path(work_dir) / "virtual_multicolor_ihc.png")
        out_path_with_legends = str(Path(work_dir) / "virtual_multicolor_ihc_with_legends.png")

    # Image conversion (PIL → OpenCV BGR)
    bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    
    # -----------------------------
    # OpenCV preprocessing (nuclear mask generation)
    # -----------------------------
    def _read_param_txt(name, default):
        p = Path(work_dir) / f"{name}.txt"
        try:
            if p.exists():
                val = float(p.read_text().strip())
                return val
        except Exception:
            pass
        return float(default)

    paramD = _read_param_txt("paramD", 41)    # Gaussian kernel size (forced to be an odd number)
    paramE = _read_param_txt("paramE", 0.0)   # Coefficient for Gaussian subtraction (0–1)
    paramF = _read_param_txt("paramF", 0.0)   # Edge threshold (>=10 enables edge enhancement)
    
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = int(paramD)
    if k % 2 == 0:
        k = max(3, k + 1)
    
    if paramE > 0:
        blur = cv2.GaussianBlur(gray, (k, k), 0)
        bg_removed = cv2.subtract(gray, (paramE * blur).astype(np.uint8))
    else:
        bg_removed = gray.copy()

    # Extract nuclei via Otsu thresholding (dark regions → white), then invert
    _, nuc_mask = cv2.threshold(bg_removed, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Optional edge enhancement when paramF ≥ 10
    if paramF >= 10:
        t1 = int(paramF)
        t2 = int(max(paramF * 2.5, t1 + 1))
        edges = cv2.Canny(bg_removed, t1, t2)
        nuc_mask = cv2.bitwise_or(nuc_mask, edges)

    # Keep background grayscale and convert nuclear regions to white
    base_gray = gray.copy()
    base_gray[nuc_mask > 0] = 255
    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
    
    # -----------------------------
    # Grid dimensions and offsets
    # -----------------------------
    offset_x = int(w/2 - v/2)
    offset_y = int(w/2 - v/2)
    nx = int(np.floor((W - w) / v)) + 1
    ny = int(np.floor((H - w) / v)) + 1
    nx = max(nx, 1)
    ny = max(ny, 1)
    
    # -----------------------------
    # df_aug → grid aggregate（each gene）
    # -----------------------------
    xs = pd.to_numeric(df_aug["x"], errors="coerce").to_numpy()
    ys = pd.to_numeric(df_aug["y"], errors="coerce").to_numpy()
    valid = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[valid].astype(int)
    ys = ys[valid].astype(int)
    
    def _grid_index(x, y):
        # Since x and y represent the top-left corner of each patch, convert them to center coordinates
        center_x = x + w // 2
        center_y = y + w // 2
        j = (center_x - offset_x) // v
        i = (center_y - offset_y) // v
        return int(i), int(j)
    
    def _robust01(A):
        A = A.astype(np.float32)
        p1, p99 = np.percentile(A, [1, 99])
        if p99 <= p1:
            p1, p99 = float(np.min(A)), float(np.max(A) + 1e-12)
        return np.clip((A - p1) / (p99 - p1 + 1e-12), 0.0, 1.0)
    
    # color assignment (each gene → BGR weights in the range 0..1)
    # Default color_table
    color_table_default = {
        "EPCAM": (0.05, 0.85, 0.95),    # epithelial cells (cyan-shifted)
        "CDX2": (0.80, 0.55, 0.95),     # intestinal epithelium (magenta-shifted)
        "CD8A": (0.05, 0.10, 0.95),     # T cells (red)
        "MS4A1": (0.95, 0.75, 0.20),    # B cells (yellow-shifted)
        "ITGAE": (0.20, 0.95, 0.25),    # Trm/CD103 (green)
        "CD68": (0.70, 0.90, 0.30),     # macrophages (yellow-green)
    }
    
    # If a custom color_sequence is provided, build a color map following gene_list order
    if color_sequence is not None:
        color_map = {}
        for idx, gene in enumerate(gene_list):
            if idx < len(color_sequence):
                color_map[gene] = color_sequence[idx]
            else:
                # If the number of genes exceeds color_sequence, fall back to a default color
                color_map[gene] = (0.6, 0.7, 0.95)    # light blue
    else:
        # If no custom sequence is provided, use the default color_table
        color_map = color_table_default
    
    def _color_for(g):
        if g in color_map:
            return np.array(color_map[g], dtype=np.float32).reshape(1,1,3)
        # If a gene has no predefined color, use a fixed fallback color (light blue)
        return np.array((0.6, 0.7, 0.95), dtype=np.float32).reshape(1,1,3)
    
    # Output overlay buffer (BGR, normalized to 0..1)
    overlay = np.zeros((H, W, 3), dtype=np.float32)
    
    for g in gene_list:
        col = f"gene_{g}"
        if col not in df_aug.columns:
            continue
        vals_all = pd.to_numeric(df_aug[col], errors="coerce").to_numpy()
        vals = vals_all[valid]
        if vals.size == 0:
            continue
        
        # --- Grid aggregation (mean value per grid cell) ---
        Grid_sum = np.zeros((ny, nx), dtype=np.float32)
        Grid_cnt = np.zeros((ny, nx), dtype=np.float32)
        
        for xx, yy, vv in zip(xs, ys, vals):
            i, j = _grid_index(xx, yy)
            if 0 <= i < ny and 0 <= j < nx:
                Grid_sum[i, j] += float(vv)
                Grid_cnt[i, j] += 1.0
        
        Grid = np.zeros_like(Grid_sum)
        mask_nz = Grid_cnt > 0
        Grid[mask_nz] = Grid_sum[mask_nz] / Grid_cnt[mask_nz]
        
        # --- Expand the grid values across all pixels (fill by patch blocks) ---
        Grid_offset = np.zeros((H, W), dtype=np.float32)
        try:
            for i in range(ny):
                for j in range(nx):
                    y0 = i * v + offset_y
                    x0 = j * v + offset_x
                    if (y0 < 0) or (x0 < 0) or (y0+v > H) or (x0+v > W):
                        continue
                    Grid_offset[y0:y0+v, x0:x0+v] = Grid[i, j]
        except Exception:
            # Only possible issue is boundary alignment near the image edges; safe to ignore and continue.
            pass
        
        # --- smoothing (Gaussian) ---
        # Use a moderate sigma for image-level smoothing (scaled by patch size)
        sigma_px = max(3, int(round(v * 2.4)))        # previously 0.6 -> 1.2 -> 2.4
        if sigma_px % 2 == 0:
            sigma_px += 1
        Grid_sm = cv2.GaussianBlur(Grid_offset, (sigma_px, sigma_px), sigma_px * 2.6)    # previously 0.65 -> 1.3 -> 2.6
        
        # --- robust intensity normalization ---
        Grid_n = _robust01(Grid_sm)
        
        # --- color composition (additive; clipped afterward) ---
        color = _color_for(g)    # (1,1,3), BGR
        overlay += Grid_n[..., None].astype(np.float32) * color
    
    # Clip composite values to the 0..1 range
    overlay = np.clip(overlay, 0.0, 1.0)
    
    # -----------------------------
    # Apply nuclear mask (zero out non-nuclear regions)
    # -----------------------------
    M = (nuc_mask.astype(np.float32) / 255.0)[..., None]  # (H, W, 1)
    overlay_masked = overlay * M
    
    # -----------------------------
    # Alpha blending
    # -----------------------------
    orig_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    # Generate a soft alpha map from expression intensity
    alpha_map = np.clip(np.mean(overlay_masked, axis=2), 0.0, 1.0).astype(np.float32)
    
    # Adjust alpha range (lower values show more background)
    alpha_min = 0.25   # lowered from 0.55 (pre-Add version)
    alpha_max = 0.65   # lowered from 1.0
    alpha = np.clip(alpha_min + (alpha_max - alpha_min) * alpha_map, 0.0, 1.0)
    alpha3 = np.dstack([alpha, alpha, alpha])
    
    comp = (
        overlay_masked * alpha3
        + (orig_bgr.astype(np.float32) / 255.0) * (1.0 - alpha3)
    )
    comp_u8 = np.clip(comp * 255.0, 0, 255).astype(np.uint8)
    
    # -----------------------------
    # Output (save to file or return a PIL image)
    # -----------------------------
    if return_image:
        # Return as a PIL.Image (convert BGR → RGB)
        comp_rgb = cv2.cvtColor(comp_u8, cv2.COLOR_BGR2RGB)
        return Image.fromarray(comp_rgb)
    else:
        # Save output files (default behavior)        
        # Save version with color legends
        legend_bgr = _add_color_legend_margin(
            comp_u8,
            gene_list,
            color_map,
            title="Virtual IHC (potentials)"
        )
        cv2.imwrite(out_path_with_legends, legend_bgr)
        print(f"[SAVED] Virtual multi-color IHC (potential/patch mode, with legend): {out_path_with_legends}")
        
        # Save main composite image (OpenCV writes BGR directly)
        cv2.imwrite(out_path, comp_u8)
        print(f"[SAVED] Virtual multi-color IHC (potential/patch mode): {out_path}")
        
        return None








def _add_color_legend_margin(img_bgr, gene_list, color_table, title="Markers"):
    """
    Add a narrow vertical margin to the right side of the figure and draw
    a simple color legend for a given mapping of labels to RGB colors.

    This is a small helper for bundle/overlay plots where we want a textual
    legend (X, Y, Z, etc.) without modifying the main axes.

    Parameters
    ----------
    fig : plt.Figure
        Target figure.
    color_map : dict[str, tuple]
        Mapping from label name to an RGB triplet in [0, 1].
    margin_ratio : float
        Fraction of the figure width that is reserved for the legend.
    """
    
    H, W = img_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text_color = (0, 0, 0)    # black (BGR)
    sample_size = 20
    line_gap = 10
    left_pad = 10
    title_gap = 12
    
    # First, measure the maximum text width to determine required margin size
    max_text_width = 0
    for g in gene_list:
        (ts_w, ts_h), _ = cv2.getTextSize(g, font, font_scale, 1)
        max_text_width = max(max_text_width, ts_w)
    
    # Also consider the title width, if provided
    if title:
        (tt_w, tt_h), _ = cv2.getTextSize(title, font, font_scale * 0.9, 1)
        max_text_width = max(max_text_width, tt_w)
    
    # Determine margin width (to the right of the original image)
    margin_width = max_text_width + sample_size + left_pad * 3 + 10
    new_W = W + margin_width
    
    # Create a new white canvas and paste the original image on the left
    new_img = np.ones((H, new_W, 3), dtype=np.uint8) * 255  # fill with white
    new_img[:, :W] = img_bgr
    
    # Draw the title (if any) and then the legend entries from top to bottom
    cursor_y = 30
    base_x = W + left_pad
    
    # Title
    if title:
        cv2.putText(new_img, title, (base_x, cursor_y), font, font_scale * 0.9, text_color, 1)
        cursor_y += int(20 + title_gap)
    
    # Each legend row (color sample rectangle + text)
    for g in gene_list:
        color_bgr = color_table.get(g, (160, 180, 240))  # Use pale blue if not defined
        if isinstance(color_bgr, (tuple, list)) and len(color_bgr) == 3:
            col = tuple(int(255 * c) if (0.0 <= c <= 1.0) else int(c) for c in color_bgr)
        else:
            col = (160, 180, 240)

        # Color sample (rectangle)
        cv2.rectangle(
            new_img,
            (base_x, cursor_y - sample_size),
            (base_x + sample_size, cursor_y),
            col,
            thickness=-1,
        )
        # Text label
        cv2.putText(
            new_img,
            g,
            (base_x + sample_size + 8, cursor_y - 4),
            font,
            font_scale,
            text_color,
            1,
        )
        cursor_y += sample_size + line_gap
    
    return new_img
















# =========================================
# MAIN FUNCTION
# =========================================
def render_bundle_overlay(img_path, df_data, triplet, out_png, params=None, use_field_columns=False, patch_width=None):
    """
    Bundle overlay visualization for a gene-expression triplet.

    Parameters
    ----------
    img_path : str or Path
        Path to the background image.
    df_data : DataFrame
        DataFrame containing spatial coordinates and gene-expression values.
        Required columns: x, y, and the gene columns specified in `triplet`.
    triplet : tuple of str
        A tuple (gene_X, gene_Y, gene_Z) specifying the three genes to visualize.
    out_png : str or Path
        Path where the output image will be saved.
    params : dict, optional
        Dictionary of rendering parameters (overrides DEFAULT_PARAMS).
        Additional options:
            - bundle_mode: "mediated" (default) or "converged"
                "mediated"  : Assumes a chain structure X→Y→Z and draws bundles accordingly.
                "converged" : Draws X→Z and Y→Z as separate bundles/streamlines.
    use_field_columns : bool
        If True, uses 'gene_Y_field' and 'gene_Z_field' columns when they exist.
    patch_width : int, optional
        Patch size used for inference. When provided, x/y are converted to patch centers.

    Returns
    -------
    bool
        True on success, False on failure.
    """
    
    try:
        # Parameter setup (respecting original DEFAULT_PARAMS)
        PARAM = DEFAULT_PARAMS.copy()
        if params:
            PARAM.update(params)
        
        # Bundle rendering mode: "mediated" (existing behavior) / "converged" (new)
        mode = (PARAM.get("bundle_mode") or "mediated").lower()
        if mode not in ("mediated", "converged"):
            mode = "mediated"
        
        # --- FIX: initialize & resolve directions before any use ---
        
        def _norm_dir(val):
            if val is None:
                return None
            s = str(val).strip().lower()
            return s if s in ("promote", "inhibit", "neutral") else None
        
        def _dir_from_df(df, dir_col, signed_col=None):
            # If an explicit direction label exists, give it highest priority
            if dir_col in df.columns:
                vs = df[dir_col].dropna()
                if not vs.empty:
                    d = _norm_dir(vs.iloc[0])
                    if d is not None:
                        return d
            # Otherwise infer from signed φ if available
            if signed_col and signed_col in df.columns:
                vs = pd.to_numeric(df[signed_col], errors="coerce").dropna()
                if not vs.empty:
                    x = float(vs.iloc[0])
                    if x > 0:
                        return "promote"
                    if x < 0:
                        return "inhibit"
                    return "neutral"
            return None
        
        def _ls_from_dir(d):
            # Use a dotted line for inhibitory edges; solid line for others (including None)
            return ":" if d == "inhibit" else None
        
        # 1) Always begin with initialization
        dir_XY = None
        dir_YZ = None
        
        # 2) Retrieve from params["relations"] if provided
        if params:
            REL = params.get("relations", {}) or {}
            dir_XY = _norm_dir(REL.get("dir_XY")) if "dir_XY" in REL else dir_XY
            dir_YZ = _norm_dir(REL.get("dir_YZ")) if "dir_YZ" in REL else dir_YZ
        
        # 3) If df_data contains explicit direction info, it takes top priority
        dir_XY_df = _dir_from_df(df_data, "dir_XY", "phi_XY_signed")
        dir_YZ_df = _dir_from_df(df_data, "dir_YZ", "phi_YZ_signed")
        if dir_XY_df is not None:
            dir_XY = dir_XY_df
        if dir_YZ_df is not None:
            dir_YZ = dir_YZ_df
        
        # --- /FIX ---
        
        # Triplet expansion
        col_X, col_Y, col_Z = triplet

        # Load image (accepts path, PIL.Image, ndarray, or file-like object).
        # compute_only mode (PDR without rendering): skip the image entirely and
        # derive the canvas size from the coordinates / patch_width.
        _compute_only = bool(PARAM.get("compute_only", False)) or (img_path is None)
        img_obj = None
        if _compute_only:
            img = None
            if patch_width:
                W = H = int(np.ceil(patch_width))
            else:
                _xx = pd.to_numeric(df_data["x"], errors="coerce").to_numpy()
                _yy = pd.to_numeric(df_data["y"], errors="coerce").to_numpy()
                W = int(np.ceil(np.nanmax(_xx))) + 1 if np.isfinite(np.nanmax(_xx)) else 1
                H = int(np.ceil(np.nanmax(_yy))) + 1 if np.isfinite(np.nanmax(_yy)) else 1
        else:
            if isinstance(img_path, (str, Path)):
                img_obj = Image.open(str(img_path)).convert("RGB")
            elif hasattr(img_path, "read"):  # file-like object
                img_obj = Image.open(img_path).convert("RGB")
            elif isinstance(img_path, Image.Image):
                img_obj = img_path.convert("RGB")
            elif isinstance(img_path, np.ndarray):
                if img_path.ndim == 2:
                    img_obj = Image.fromarray(img_path.astype(np.uint8), mode="L").convert("RGB")
                elif img_path.ndim == 3:
                    img_obj = Image.fromarray(img_path.astype(np.uint8)).convert("RGB")
                else:
                    raise ValueError("Unsupported ndarray shape for image.")
            else:
                raise ValueError("img_path must be a path, file-like object, PIL.Image, or ndarray.")
            img = img_obj
            W, H = img.size
        
        # Validate that required columns exist
        required_cols = ['x', 'y', col_X, col_Y, col_Z]
        missing_cols = [c for c in required_cols if c not in df_data.columns]
        if missing_cols:
            print(f"[ERROR] Missing columns: {missing_cols}")
            return False
        
        # Extract coordinate and expression data
        x = pd.to_numeric(df_data['x'], errors="coerce").to_numpy()
        y = pd.to_numeric(df_data['y'], errors="coerce").to_numpy()
        
        # Convert patch top-left coordinates to patch-center coordinates
        if patch_width is not None:
            x = x + patch_width // 2
            y = y + patch_width // 2
        
        X = pd.to_numeric(df_data[col_X], errors="coerce").to_numpy()
        Y = pd.to_numeric(df_data[col_Y], errors="coerce").to_numpy()
        Z = pd.to_numeric(df_data[col_Z], errors="coerce").to_numpy()
        
        # Mask invalid entries (NaN or ±inf)
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
        x, y, X, Y, Z = x[mask], y[mask], X[mask], Y[mask], Z[mask]
        
        if len(x) == 0:
            print("[ERROR] No valid data points")
            return False
        
        # Normalize expression values (scale each to the 0–1 range)
        X, Y, Z = minmax01(X), minmax01(Y), minmax01(Z)
        
        # Construct pixel-coordinate array
        points_px = np.column_stack([x.astype(float), y.astype(float)])
        
        # Clip coordinates to ensure they stay within the image boundaries
        points_px[:, 0] = np.clip(points_px[:, 0], 0, W - 1)
        points_px[:, 1] = np.clip(points_px[:, 1], 0, H - 1)
        
        # =========================================
        # PATH GENERATION
        # =========================================
        if mode == "mediated":
            qX = np.quantile(X, PARAM["seed_q"])
            qY_low = np.quantile(Y, PARAM["low_q"])
            qZ_low = np.quantile(Z, PARAM["low_q"])
            qY_hi = np.quantile(Y, PARAM["target_q"])
            qZ_hi = np.quantile(Z, PARAM["target_q"])
            qY_switch = np.quantile(Y, PARAM["switch_q"])
            
            seeds_mask = (X >= qX) & (Y <= qY_low) & (Z <= qZ_low)
            targets_mask = (Y >= qY_hi) & (Z >= qZ_hi)
            
            if not np.any(seeds_mask):
                order = np.argsort(-X)
                seeds_idx = order[:min(200, len(order))]
            else:
                seeds_idx = np.where(seeds_mask)[0]
            
            knn = NearestNeighbors(n_neighbors=PARAM["knn_k"]).fit(np.column_stack([x, y]))
            rng = np.random.default_rng(42)
            
            def trace_path(idx_start):
                path = [idx_start]
                phase = "XY"
                visited = {idx_start}
                noninc_left = PARAM["nonincreasing_budget"]
                
                for _ in range(PARAM["max_steps"]):
                    i = path[-1]
                    if targets_mask[i]:
                        break
                    if phase == "XY" and Y[i] >= qY_switch:
                        phase = "YZ"
                    
                    dist, nbrs = knn.kneighbors([[x[i], y[i]]], n_neighbors=PARAM["knn_k"], return_distance=True)
                    dist = dist[0]
                    nbrs = nbrs[0]
                    
                    cands = []
                    for d, j in zip(dist, nbrs):
                        if j == i or j in visited:
                            continue
                        Delta = (Y[j] - Y[i]) if phase == "XY" else (Z[j] - Z[i])
                        score = dist_w(d, PARAM["sigma_dist"]) * (Delta - PARAM["epsilon_down"])
                        cands.append((j, float(Delta), float(score)))
                    
                    if len(cands) == 0:
                        break
                    
                    cands.sort(key=lambda t: t[2], reverse=True)
                    top = cands[:max(1, PARAM["top_m"])]
                    
                    max_score = top[0][2]
                    if max_score <= 0.0:
                        if noninc_left <= 0:
                            break
                        best_j = int(top[0][0])
                        path.append(best_j)
                        visited.add(best_j)
                        noninc_left -= 1
                        continue
                    
                    #scores = np.array([max(s, 1e-9) for _, _, s in top], float)
                    #weights = scores ** (1.0 / max(1e-6, PARAM["tau_pow"]))
                    #probs = weights / weights.sum()
                    #choice = rng.choice(len(top), p=probs)
                    
                    scores = np.array([max(s, 1e-9) for _, _, s in top], float)

                    # Convert scores into sampling weights using a softened power function.
                    # This encourages stochastic selection among high-scoring neighbors.
                    weights = scores ** (1.0 / max(1e-6, PARAM["tau_pow"]))

                    # Normalize weights to obtain probabilities.
                    total = weights.sum()

                    if (not np.isfinite(total)) or (total <= 0):
                        # Fallback: if numerical instability occurs, use a uniform distribution.
                        probs = np.full_like(weights, 1.0 / len(weights), dtype=float)
                    else:
                        probs = weights / total

                    # Randomly select a candidate index according to the computed probabilities.
                    choice = rng.choice(len(top), p=probs)
                    
                    best_j = int(top[choice][0])
                    
                    path.append(best_j)
                    visited.add(best_j)
                
                return path
            
            # Generate paths
            seed_idx = seeds_idx[:PARAM["max_paths"]]
            paths_idx = []

            for s in seed_idx:
                # For each seed, generate multiple stochastic path trials
                for _ in range(PARAM["repeats_per_seed"]):
                    # Stop if the global maximum number of paths has been reached
                    if len(paths_idx) >= PARAM["max_paths"]:
                        break
                    
                    p = trace_path(int(s))  # Trace a single XY→YZ-mediated path

                    # Keep only sufficiently long paths (>=3 points)
                    if len(p) >= 3:
                        paths_idx.append(p)

                # Early stop once enough paths were collected
                if len(paths_idx) >= PARAM["max_paths"]:
                    break
            
            # If no valid paths exist, skip overlay generation for this triplet
            if len(paths_idx) == 0:
                # print("[WARNING] No valid paths found")
                print("[INFO] No valid mediated paths found (skip)")
                return False
            
            paths_idx_XZ = None
            paths_idx_YZconv = None
            seeds_idx_XZ = None
            seeds_idx_YZ = None
        
        else:
            # ---- Converged mode: follow X→Z and Y→Z as two independent bundles ----
            #
            # The default quantiles (seed_q / low_q / target_q) are replaced by
            # relaxed “converged-mode” values when provided. If not provided,
            # fall back to the standard parameters.

            seed_q_c   = PARAM.get("seed_q_converged",   PARAM["seed_q"])
            low_q_c    = PARAM.get("low_q_converged",    PARAM["low_q"])
            target_q_c = PARAM.get("target_q_converged", PARAM["target_q"])

            # Converged-mode variants of the tolerances
            epsilon_c  = PARAM.get("epsilon_down_converged", PARAM["epsilon_down"])
            noninc_c   = PARAM.get("nonincreasing_budget_converged",
                                   PARAM["nonincreasing_budget"])

            # Compute quantiles for seed selection in the converged scenario
            qX_hi  = np.quantile(X, seed_q_c)
            qY_hi  = np.quantile(Y, seed_q_c)
            qZ_low = np.quantile(Z, low_q_c)
            qZ_hi  = np.quantile(Z, target_q_c)

            # Seed for X→Z tracing:
            #   X high ∧ Z low → candidate starting points for paths driven toward Z
            seeds_mask_XZ = (X >= qX_hi) & (Z <= qZ_low)
            if np.any(seeds_mask_XZ):
                seeds_idx_XZ = np.where(seeds_mask_XZ)[0]
            else:
                # Fallback: take top-X cells (highest X expression)
                order = np.argsort(-X)
                seeds_idx_XZ = order[:min(200, len(order))]

            # Seed for Y→Z tracing:
            #   Y high ∧ Z low → candidate sources for a second family of bundles
            seeds_mask_YZ = (Y >= qY_hi) & (Z <= qZ_low)
            if np.any(seeds_mask_YZ):
                seeds_idx_YZ = np.where(seeds_mask_YZ)[0]
            else:
                # Fallback: take top-Y cells (highest Y expression)
                order = np.argsort(-Y)
                seeds_idx_YZ = order[:min(200, len(order))]
            
            targets_mask_Z = (Z >= qZ_hi)
            
            knn = NearestNeighbors(n_neighbors=PARAM["knn_k"]).fit(np.column_stack([x, y]))
            rng = np.random.default_rng(42)
            
            def trace_pair(idx_start, target_vals, targets_mask):
                """
                Single-phase path tracing from a source cell toward a target marker
                (here the target dimension is Z).  Unlike the mediated mode,
                this function performs a one-directional ascent purely along
                the target dimension.
                """
                path = [idx_start]
                visited = {idx_start}
                noninc_left = noninc_c   # Remaining budget for allowing local non-ascending moves
                
                for _ in range(PARAM["max_steps"]):
                    i = path[-1]

                    # Stop if the current cell already satisfies the target condition (Z ≥ high quantile)
                    if targets_mask[i]:
                        break
                    
                    # Neighborhood search (k-nearest neighbors in 2D space)
                    dist, nbrs = knn.kneighbors(
                        [[x[i], y[i]]],
                        n_neighbors=PARAM["knn_k"],
                        return_distance=True
                    )
                    dist = dist[0]
                    nbrs = nbrs[0]

                    cands = []
                    for d, j in zip(dist, nbrs):
                        if j == i or j in visited:
                            continue

                        # Evaluate only the increment in the target trajectory (Z[j] - Z[i])
                        Delta = target_vals[j] - target_vals[i]

                        # Score = spatial weight × (increment − epsilon)
                        # epsilon_c relaxes the strict monotonicity requirement
                        score = dist_w(d, PARAM["sigma_dist"]) * (Delta - epsilon_c)

                        cands.append((j, float(Delta), float(score)))

                    # No viable neighbors → terminate path
                    if len(cands) == 0:
                        break
                    
                    cands.sort(key=lambda t: t[2], reverse=True)
                    top = cands[:max(1, PARAM["top_m"])]
                    
                    max_score = top[0][2]
                    if max_score <= 0.0:
                        if noninc_left <= 0:
                            break
                        best_j = int(top[0][0])
                        path.append(best_j)
                        visited.add(best_j)
                        noninc_left -= 1
                        continue
                    
                    # Score-based stochastic selection among the top-ranked candidates.
                    # Each neighbor's score is lower-bounded by 1e-9 to avoid zero weights.
                    scores = np.array([max(s, 1e-9) for _, _, s in top], float)

                    # Convert scores into sampling weights using a temperature-like power.
                    # Smaller tau_pow → more deterministic; larger → more random.
                    weights = scores ** (1.0 / max(1e-6, PARAM["tau_pow"]))

                    total = weights.sum()
                    if (not np.isfinite(total)) or (total <= 0):
                        # Fallback to uniform probabilities if weights are degenerate
                        probs = np.full_like(weights, 1.0 / len(weights), dtype=float)
                    else:
                        probs = weights / total

                    # Randomly choose the next neighbor according to the derived probabilities
                    choice = rng.choice(len(top), p=probs)
                    best_j = int(top[choice][0])

                    # Append the selected neighbor to the path
                    path.append(best_j)
                    visited.add(best_j)
                
                return path
            
            paths_idx_XZ = []
            paths_idx_YZconv = []
            
            seed_idx_XZ = seeds_idx_XZ[:PARAM["max_paths"]]
            for s in seed_idx_XZ:
                for _ in range(PARAM["repeats_per_seed"]):
                    if len(paths_idx_XZ) >= PARAM["max_paths"]:
                        break
                    p = trace_pair(int(s), Z, targets_mask_Z)
                    if len(p) >= 3:
                        paths_idx_XZ.append(p)
                if len(paths_idx_XZ) >= PARAM["max_paths"]:
                    break
            
            seed_idx_YZ = seeds_idx_YZ[:PARAM["max_paths"]]
            for s in seed_idx_YZ:
                for _ in range(PARAM["repeats_per_seed"]):
                    if len(paths_idx_YZconv) >= PARAM["max_paths"]:
                        break
                    p = trace_pair(int(s), Z, targets_mask_Z)
                    if len(p) >= 3:
                        paths_idx_YZconv.append(p)
                if len(paths_idx_YZconv) >= PARAM["max_paths"]:
                    break
            
            if len(paths_idx_XZ) == 0 and len(paths_idx_YZconv) == 0:
                #print("[WARNING] No valid converged paths found")
                print("[INFO] No valid converged paths found (skip)")
                return False
            
            # Ensure compatibility with the mediated-mode variables
            if len(seeds_idx_XZ) + len(seeds_idx_YZ) > 0:
                seeds_idx = np.concatenate([seeds_idx_XZ, seeds_idx_YZ])
            else:
                seeds_idx = np.array([], dtype=int)
            paths_idx = []
        
        # =========================================
        # compute_only (PDR): paths were found above (else we already returned
        # False), so this triplet "draws" a non-empty bundle. Skip all rendering.
        # =========================================
        if _compute_only:
            return True

        # =========================================
        # VECTOR FIELD (optional)
        # =========================================
        stream_has_field = False
        if PARAM.get("stream_enable", False):
            # Whether to use precomputed field columns
            if use_field_columns and f"{col_Y}_field" in df_data.columns and f"{col_Z}_field" in df_data.columns:
                valY_all = pd.to_numeric(df_data[f"{col_Y}_field"], errors="coerce").to_numpy()
                valZ_all = pd.to_numeric(df_data[f"{col_Z}_field"], errors="coerce").to_numpy()
                valY = valY_all[mask]
                valZ = valZ_all[mask]
            else:
                valY = Y
                valZ = Z
            
            # grid generate
            grid_res = PARAM["stream_grid_res"]
            xg = np.arange(0, W, grid_res)
            yg = np.arange(0, H, grid_res)
            Xg, Yg = np.meshgrid(xg, yg)
            
            # Interpolation
            try:
                VY_lin = griddata(points_px, valY, (Xg, Yg), method="linear")
                VY_nn = griddata(points_px, valY, (Xg, Yg), method="nearest")
                VY_grid = np.where(np.isfinite(VY_lin), VY_lin, VY_nn)
                
                VZ_lin = griddata(points_px, valZ, (Xg, Yg), method="linear")
                VZ_nn = griddata(points_px, valZ, (Xg, Yg), method="nearest")
                VZ_grid = np.where(np.isfinite(VZ_lin), VZ_lin, VZ_nn)
            except Exception as e:
                print(f"[WARNING] Interpolation failed: {e}")
                VY_grid = np.zeros_like(Xg)
                VZ_grid = np.zeros_like(Xg)
            
            # Compute gradients
            gradY_y, gradY_x = np.gradient(VY_grid)
            gradZ_y, gradZ_x = np.gradient(VZ_grid)
            
            # Vector field (X→Y)
            Vx_XY = gradY_x
            Vy_XY = gradY_y
            # Vector field (Y→Z or in the Z direction)
            Vx_YZ = gradZ_x
            Vy_YZ = gradZ_y
            
            # Normalize
            mag_XY = np.sqrt(Vx_XY**2 + Vy_XY**2) + 1e-8
            Vx_XY /= mag_XY
            Vy_XY /= mag_XY
            
            mag_YZ = np.sqrt(Vx_YZ**2 + Vy_YZ**2) + 1e-8
            Vx_YZ /= mag_YZ
            Vy_YZ /= mag_YZ
            
            stream_has_field = True
        
        # Convert paths into pixel coordinates
        Ps_XY = []
        Ps_YZ = []
        Ps_XZ = []
        Ps_YZconv = []
        
        if mode == "mediated":
            for idx_path in paths_idx:
                P = np.column_stack([x[idx_path], y[idx_path]])
                Ps_XY.append(P)  # Later split into XY / YZ segments during rendering
        else:
            for idx_path in paths_idx_XZ:
                P = np.column_stack([x[idx_path], y[idx_path]])
                Ps_XZ.append(P)
            for idx_path in paths_idx_YZconv:
                P = np.column_stack([x[idx_path], y[idx_path]])
                Ps_YZconv.append(P)
        
        # List of all paths (used for density-based linewidth)
        if mode == "mediated":
            Ps_all = Ps_XY
        else:
            Ps_all = Ps_XZ + Ps_YZconv
        
        # =========================================
        # PLOTTING
        # =========================================
        fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
        ax.imshow(img, extent=[0, W, H, 0], origin="upper")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        
        # ========== Draw gene expression fields (additive composition) ==========
        if PARAM.get("show_expression", False):
            expr_alpha = PARAM.get("expression_alpha", 0.5)
            sigma = PARAM.get("expression_sigma", 10.0)
            threshold = PARAM.get("expression_threshold", 0.0)
            raster_radius = PARAM.get("expression_raster_radius", 3.0)
            
            def _create_expression_map(vals, mask_expr):
                """
                Place expression values directly at cell locations and smooth with blur.
                Returns an expression map of shape (H, W).
                """
                if not np.any(mask_expr):
                    return np.zeros((H, W), dtype=np.float32)
                
                pts = points_px[mask_expr]
                v = vals[mask_expr]
                
                # Create raw expression map
                expr_map = np.zeros((H, W), dtype=np.float32)
                count_map = np.zeros((H, W), dtype=np.float32)
                
                # Draw each cell as a small disk
                r = int(np.ceil(raster_radius))
                for (px, py), val in zip(pts, v):
                    ix = int(np.round(px))
                    iy = int(np.round(py))
                    
                    if not (0 <= ix < W and 0 <= iy < H):
                        continue
                    
                    # Fill circular region
                    y_min = max(0, iy - r)
                    y_max = min(H, iy + r + 1)
                    x_min = max(0, ix - r)
                    x_max = min(W, ix + r + 1)
                    
                    for ny in range(y_min, y_max):
                        for nx in range(x_min, x_max):
                            dx = nx - ix
                            dy = ny - iy
                            dist = np.sqrt(dx * dx + dy * dy)
                            
                            if dist <= raster_radius:
                                w = np.exp(-(dist**2) / (2 * (raster_radius / 2.5)**2))
                                expr_map[ny, nx] += val * w
                                count_map[ny, nx] += w
                
                # Normalize by accumulated weights
                mask_valid = count_map > 1e-6
                expr_map[mask_valid] /= count_map[mask_valid]
                
                # Smooth with Gaussian blur
                if sigma > 0:
                    expr_smooth = gaussian_filter(expr_map, sigma)
                else:
                    expr_smooth = expr_map.copy()
                
                # Normalize and adjust contrast
                if expr_smooth.max() > 0:
                    normalize_factor = PARAM.get("expression_normalize_factor", 1.5)
                    expr_smooth = expr_smooth / (expr_smooth.max() * normalize_factor)
                    contrast_power = PARAM.get("expression_contrast_power", 0.8)
                    expr_smooth = np.power(np.clip(expr_smooth, 0, 1), contrast_power)
                    expr_smooth = np.clip(expr_smooth, 0, 1)
                
                # Mask low-expression regions
                display_threshold = PARAM.get("expression_display_threshold", 0.01)
                expr_smooth = np.where(expr_smooth < display_threshold, 0, expr_smooth)
                
                return expr_smooth
            
            # Construct expression maps for each gene
            mask_X = X >= threshold
            expr_map_X = _create_expression_map(X, mask_X)
            
            mask_Y = Y >= threshold
            expr_map_Y = _create_expression_map(Y, mask_Y)
            
            mask_Z = Z >= threshold
            expr_map_Z = _create_expression_map(Z, mask_Z)
            
            # additive composition
            expression_overlay = np.zeros((H, W, 3), dtype=np.float32)
            expression_overlay += expr_map_X[..., None] * np.array(PARAM["color_X"][:3])
            expression_overlay += expr_map_Y[..., None] * np.array(PARAM["color_Y"][:3])
            expression_overlay += expr_map_Z[..., None] * np.array(PARAM["color_Z"][:3])
            expression_overlay = np.clip(expression_overlay, 0, 1)
            
            # Create RGBA and draw
            rgba = np.zeros((H, W, 4), dtype=np.float32)
            rgba[..., :3] = expression_overlay
            rgba[..., 3] = np.clip(np.mean(expression_overlay, axis=2) * expr_alpha, 0, 1)
            ax.imshow(rgba, extent=[0, W, H, 0], origin="upper", interpolation="bilinear")
        
        # ========== Draw gene-expression paths ==========
        # Line width based on local path density
        if PARAM["width_by_density"] and len(Ps_all) > 0:
            Dw = rasterize_points(Ps_all, W, H)
            Dw = gaussian_filter(Dw, PARAM["density_sigma_render"])
            Dw = Dw / (Dw.max() + 1e-8)
        else:
            Dw = None
        
        if mode == "mediated":
            for idx_path, P in zip(paths_idx, Ps_XY):
                y_vals = Y[idx_path]
                above = np.where(y_vals >= qY_switch)[0]

                # First point that exceeds the Y-threshold
                if above.size > 0:
                    cut = int(above[0])
                else:
                    # If nothing exceeds → treat entire path as XY segment
                    cut = len(P)

                seg1 = P[:max(2, cut + 1)]   # XY segment
                seg2 = P[max(1, cut):]       # YZ segment

                # ---- Draw XY segment ----
                if len(seg1) >= 2:
                    if Dw is not None:
                        ix = np.clip(seg1[:, 0].astype(int), 0, W - 1)
                        iy = np.clip(seg1[:, 1].astype(int), 0, H - 1)
                        lw = PARAM["lw_base"] * (1.0 + 1.8 * Dw[iy, ix].mean())
                    else:
                        lw = PARAM["lw_base"]

                    color_xy = PARAM["color_XY"]
                    if isinstance(color_xy, (list, tuple)) and len(color_xy) == 4:
                        alpha_xy = color_xy[3]
                        color_xy = color_xy[:3]
                    else:
                        alpha_xy = PARAM["alpha"]

                    ax.plot(
                        seg1[:, 0], seg1[:, 1],
                        color=color_xy,
                        alpha=alpha_xy,
                        linewidth=lw,
                        linestyle=_ls_from_dir(dir_XY)
                    )
                
                # ---- Draw YZ segment ----
                if len(seg2) >= 2:
                    if Dw is not None:
                        ix = np.clip(seg2[:, 0].astype(int), 0, W - 1)
                        iy = np.clip(seg2[:, 1].astype(int), 0, H - 1)
                        lw = PARAM["lw_base"] * (1.0 + 1.8 * Dw[iy, ix].mean())
                    else:
                        lw = PARAM["lw_base"]
                    
                    color_yz = PARAM["color_YZ"]
                    if isinstance(color_yz, (list, tuple)) and len(color_yz) == 4:
                        alpha_yz = color_yz[3]
                        color_yz = color_yz[:3]
                    else:
                        alpha_yz = PARAM["alpha"]
                    
                    ax.plot(
                        seg2[:, 0], seg2[:, 1],
                        color=color_yz,
                        alpha=alpha_yz,
                        linewidth=lw,
                        linestyle=_ls_from_dir(dir_YZ)
                    )
        else:
            # Converged mode: draw bundles for X→Z
            for P in Ps_XZ:
                if len(P) < 2:
                    continue
                
                # Density-based dynamic line width
                if Dw is not None:
                    ix = np.clip(P[:, 0].astype(int), 0, W - 1)
                    iy = np.clip(P[:, 1].astype(int), 0, H - 1)
                    lw = PARAM["lw_base"] * (1.0 + 1.8 * Dw[iy, ix].mean())
                else:
                    lw = PARAM["lw_base"]

                # Color and alpha handling (BGR or RGB triplet or quadruple)
                color_xz = PARAM["color_XY"]
                if isinstance(color_xz, (list, tuple)) and len(color_xz) == 4:
                    alpha_xz = color_xz[3]
                    color_xz = color_xz[:3]
                else:
                    alpha_xz = PARAM["alpha"]

                ax.plot(
                    P[:, 0], P[:, 1],
                    color=color_xz,
                    alpha=alpha_xz,
                    linewidth=lw,
                    linestyle=_ls_from_dir(dir_XY)  # Reuse XY direction style for X→Z
                )
            
            # converged: Y->Z 用 bundle
            for P in Ps_YZconv:
                if len(P) < 2:
                    continue
                if Dw is not None:
                    ix = np.clip(P[:, 0].astype(int), 0, W - 1)
                    iy = np.clip(P[:, 1].astype(int), 0, H - 1)
                    lw = PARAM["lw_base"] * (1.0 + 1.8 * Dw[iy, ix].mean())
                else:
                    lw = PARAM["lw_base"]
                
                color_yzconv = PARAM["color_YZ"]
                if isinstance(color_yzconv, (list, tuple)) and len(color_yzconv) == 4:
                    alpha_yzconv = color_yzconv[3]
                    color_yzconv = color_yzconv[:3]
                else:
                    alpha_yzconv = PARAM["alpha"]
                
                ax.plot(
                    P[:, 0], P[:, 1],
                    color=color_yzconv,
                    alpha=alpha_yzconv,
                    linewidth=lw,
                    linestyle=_ls_from_dir(dir_YZ)  # Use YZ direction label for Y→Z segment
                )
        
        # Streamlines
        if PARAM.get("stream_enable", False) and stream_has_field:
            # Color and transparency for XY / XZ streamlines
            stream_color_xy = PARAM["color_XY"]
            if isinstance(stream_color_xy, (list, tuple)) and len(stream_color_xy) == 4:
                stream_alpha_xy = stream_color_xy[3]
                stream_color_xy = stream_color_xy[:3]
            else:
                stream_alpha_xy = PARAM.get("alpha", 0.7)
            
            # Color and transparency for YZ / Z-direction streamlines
            stream_color_yz = PARAM["color_YZ"]
            if isinstance(stream_color_yz, (list, tuple)) and len(stream_color_yz) == 4:
                stream_alpha_yz = stream_color_yz[3]
                stream_color_yz = stream_color_yz[:3]
            else:
                stream_alpha_yz = PARAM.get("alpha", 0.7)
            
            if mode == "mediated":
                if len(seeds_idx) > 0:
                    seed_xy = points_px[seeds_idx[:min(len(seeds_idx), PARAM["max_paths"])]]
                    try:
                        ax.streamplot(
                            xg, yg, Vx_XY, Vy_XY,
                            start_points=seed_xy, integration_direction="forward",
                            density=PARAM["stream_density_XY"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_xy,
                            arrowsize=PARAM["stream_arrowsize"],
                            broken_streamlines=False
                        )
                    except Exception:
                        ax.streamplot(
                            xg, yg, Vx_XY, Vy_XY,
                            density=PARAM["stream_density_XY"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_xy,
                            arrowsize=PARAM["stream_arrowsize"]
                        )
                
                ax.streamplot(
                    xg, yg, Vx_YZ, Vy_YZ,
                    density=PARAM["stream_density_YZ"],
                    maxlength=PARAM["stream_maxlength"],
                    linewidth=PARAM["stream_linewidth"],
                    color=stream_color_yz,
                    arrowsize=PARAM["stream_arrowsize"]
                )
            else:
                # converged: Separate seed sets for X→Z and Y→Z using the Z-gradient field (Vx_YZ, Vy_YZ)
                if seeds_idx_XZ is not None and len(seeds_idx_XZ) > 0:
                    seed_xy_XZ = points_px[seeds_idx_XZ[:min(len(seeds_idx_XZ), PARAM["max_paths"])]]
                    try:
                        ax.streamplot(
                            xg, yg, Vx_YZ, Vy_YZ,
                            start_points=seed_xy_XZ, integration_direction="forward",
                            density=PARAM["stream_density_XY"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_xy,
                            arrowsize=PARAM["stream_arrowsize"],
                            broken_streamlines=False
                        )
                    except Exception:
                        ax.streamplot(
                            xg, yg, Vx_YZ, Vy_YZ,
                            density=PARAM["stream_density_XY"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_xy,
                            arrowsize=PARAM["stream_arrowsize"]
                        )
        
                if seeds_idx_YZ is not None and len(seeds_idx_YZ) > 0:
                    seed_xy_YZ = points_px[seeds_idx_YZ[:min(len(seeds_idx_YZ), PARAM["max_paths"])]]
                    try:
                        ax.streamplot(
                            xg, yg, Vx_YZ, Vy_YZ,
                            start_points=seed_xy_YZ, integration_direction="forward",
                            density=PARAM["stream_density_YZ"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_yz,
                            arrowsize=PARAM["stream_arrowsize"],
                            broken_streamlines=False
                        )
                    except Exception:
                        ax.streamplot(
                            xg, yg, Vx_YZ, Vy_YZ,
                            density=PARAM["stream_density_YZ"],
                            maxlength=PARAM["stream_maxlength"],
                            linewidth=PARAM["stream_linewidth"],
                            color=stream_color_yz,
                            arrowsize=PARAM["stream_arrowsize"]
                        )
        
        # save
        plt.tight_layout(pad=0)
        plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        
        return True
    
    except Exception as e:
        print(f"[ERROR] Failed to render bundle overlay: {e}")
        import traceback
        traceback.print_exc()
        return False







# ===========================
# Main: scrna_mapping
# ===========================


# parallel utilities
from heapq import heappush, heappop
import itertools

# =========================
# Global shared state for parallel execution
# =========================
_GLOBAL_TRIP_FIELDS = None    # dict: gene -> np.ndarray (inverse-square field)
_GLOBAL_Q = None
_GLOBAL_BIN_QMIN = None
_GLOBAL_BIN_QMAX = None
_GLOBAL_EDGE_STRATEGY = None
_GLOBAL_EDGE_PERCENTILE = None
_GLOBAL_TAU_EDGE = None
_GLOBAL_TOPK_PER_SOURCE = None
_GLOBAL_PATH_SCORE_TH = None
    

def _init_worker_parallel(
    trip_fields, Q, bin_qmin, bin_qmax,
    edge_strategy, edge_percentile, tau_edge,
    topk_per_source, path_score_threshold
):
    """
    Called once at pool initialization.
    Only lightweight, pickle-friendly objects are stored in module-level globals
    so that worker processes can access shared read-only configuration.
    """
    global _GLOBAL_TRIP_FIELDS, _GLOBAL_Q
    global _GLOBAL_BIN_QMIN, _GLOBAL_BIN_QMAX
    global _GLOBAL_EDGE_STRATEGY, _GLOBAL_EDGE_PERCENTILE
    global _GLOBAL_TAU_EDGE, _GLOBAL_TOPK_PER_SOURCE
    global _GLOBAL_PATH_SCORE_TH
    
    _GLOBAL_TRIP_FIELDS = trip_fields
    _GLOBAL_Q = Q
    _GLOBAL_BIN_QMIN = bin_qmin
    _GLOBAL_BIN_QMAX = bin_qmax
    _GLOBAL_EDGE_STRATEGY = edge_strategy
    _GLOBAL_EDGE_PERCENTILE = edge_percentile
    _GLOBAL_TAU_EDGE = tau_edge
    _GLOBAL_TOPK_PER_SOURCE = topk_per_source
    _GLOBAL_PATH_SCORE_TH = path_score_threshold




def _worker_triplet_eval(args):
    """
    Worker function: receives a triplet (A, B, C),
    evaluates all permutations, selects the best ordering (X, Y, Z),
    and computes X→Y→Z evaluation metrics.
    """
    
    def _pair_corr_and_sign(x, y):
        # Pearson correlation sign (symmetric).
        # Safely handles NaN/inf values and constant arrays.
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]; y = y[mask]
        if x.size < 3:
            return np.nan, 0.0
        if np.all(x == x[0]) or np.all(y == y[0]):
            return np.nan, 0.0
        r = np.corrcoef(x, y)[0, 1]
        if np.isnan(r):
            return np.nan, 0.0
        s = float(np.sign(r))
        return float(r), s
    
    def _sign_dir_from_discrete(X_src, X_dst):
        X_src = np.asarray(X_src, dtype=int)
        X_dst = np.asarray(X_dst, dtype=int)
        assert X_src.shape == X_dst.shape
        Qs = int(X_src.max()) + 1
        Qd = int(X_dst.max()) + 1
        n = X_src.size
        if n == 0:
            return None, 0.0
        
        mu_all = X_dst.mean()
        best_phi = -1.0
        best_dir = None
        for b in range(Qs):
            idx = (X_src == b)
            if not np.any(idx):
                continue
            p_all = np.bincount(X_dst, minlength=Qd).astype(float)
            p_all /= p_all.sum() if p_all.sum() > 0 else 1.0
            p_cond = np.bincount(X_dst[idx], minlength=Qd).astype(float)
            p_cond /= p_cond.sum() if p_cond.sum() > 0 else 1.0
            tv = 0.5 * np.abs(p_cond - p_all).sum()
            mu_cond = X_dst[idx].mean()
            dir_here = "promote" if mu_cond > mu_all else ("inhibit" if mu_cond < mu_all else "neutral")
            if tv > best_phi:
                best_phi = tv
                best_dir = dir_here
        
        sign = 1.0 if best_dir == "promote" else (-1.0 if best_dir == "inhibit" else 0.0)
        return best_dir, sign
    
    try:
        A, B, C = args
        fA = _GLOBAL_TRIP_FIELDS[A]
        fB = _GLOBAL_TRIP_FIELDS[B]
        fC = _GLOBAL_TRIP_FIELDS[C]
        
        # Discretization (shared binning for all three variables)
        (Aq, Bq, Cq), _ = _equal_width_discretize_common(
            [fA, fB, fC],
            Q=_GLOBAL_Q,
            qmin=_GLOBAL_BIN_QMIN,
            qmax=_GLOBAL_BIN_QMAX,
            jitter=1e-9,
            rng=None
        )
        
        # φ-matrix
        phi_mat = _phi_matrix_triplet(Aq, Bq, Cq)
        
        # --- φ-values based on the original labeling (A, B, C), for reference ---
        phi_BA = float(phi_mat.loc["gene_B", "gene_A"])
        phi_AB = float(phi_mat.loc["gene_A", "gene_B"])
        phi_CB = float(phi_mat.loc["gene_C", "gene_B"])
        phi_BC = float(phi_mat.loc["gene_B", "gene_C"])
        asym_AB = phi_BA - phi_AB
        asym_BC = phi_CB - phi_BC
        
        # Correlations and signs based on the original labeling
        corr_AB, sign_AB_orig = _pair_corr_and_sign(fA, fB)
        corr_BC, sign_BC_orig = _pair_corr_and_sign(fB, fC)
        corr_CA, sign_CA_orig = _pair_corr_and_sign(fC, fA)
        
        # --- Determine the optimal ordering ---
        score, chain = _best_chain_score(phi_mat)
        
        # Map placeholder names to actual gene symbols
        gene_map = {'gene_A': A, 'gene_B': B, 'gene_C': C}
        best_chain_genes = tuple(gene_map[g] for g in chain)
        
        # --- Evaluation in the optimal order (X, Y, Z) ---
        x, y, z = chain  # placeholder labels
        X, Y, Z = best_chain_genes  # actual gene symbols
        
        # φ-values and asymmetry in the optimal order
        phi_YX = float(phi_mat.loc[y, x])  # X→Y
        phi_XY = float(phi_mat.loc[x, y])
        phi_ZY = float(phi_mat.loc[z, y])  # Y→Z
        phi_YZ = float(phi_mat.loc[y, z])
        
        asym_XY = phi_YX - phi_XY
        asym_YZ = phi_ZY - phi_YZ
        
        # Continuous-value correlation in the optimal order
        fX = _GLOBAL_TRIP_FIELDS[X]
        fY = _GLOBAL_TRIP_FIELDS[Y]
        fZ = _GLOBAL_TRIP_FIELDS[Z]
        
        corr_XY, sign_XY = _pair_corr_and_sign(fX, fY)
        corr_YZ, sign_YZ = _pair_corr_and_sign(fY, fZ)
        corr_ZX, sign_ZX = _pair_corr_and_sign(fZ, fX)
        
        # Discrete-value directional sign in the optimal order
        Xq = {A: Aq, B: Bq, C: Cq}[X]
        Yq = {A: Aq, B: Bq, C: Cq}[Y]
        Zq = {A: Aq, B: Bq, C: Cq}[Z]
        
        dir_XY, sign_XY_disc = _sign_dir_from_discrete(Xq, Yq)
        dir_YZ, sign_YZ_disc = _sign_dir_from_discrete(Yq, Zq)
        
        # Signed φ-values (based on discrete directional sign)
        phi_YX_signed = phi_YX * sign_XY_disc
        phi_ZY_signed = phi_ZY * sign_YZ_disc
        
        # edgeInfo
        edges_raw = _edges_from_phi(
            phi_mat,
            strategy=_GLOBAL_EDGE_STRATEGY,
            tau=_GLOBAL_TAU_EDGE,
            perc=_GLOBAL_EDGE_PERCENTILE,
            topk_per_source=_GLOBAL_TOPK_PER_SOURCE
        )
        edges_pruned = _prune_phixer(edges_raw, phi_mat)
        
        keep = (score >= _GLOBAL_PATH_SCORE_TH)
        
        return {
            # --- Basic information ---
            "triplet": (A, B, C),
            "best_chain_genes": best_chain_genes,  # (X, Y, Z)
            "keep": keep,
            "score": float(score),
            "chain": chain,  # placeholder ordering
            
            # --- Evaluation in the optimal order (X→Y→Z) ---
            "phi_YX": phi_YX,  # X→Y
            "phi_XY": phi_XY,  # Y→X (reverse)
            "phi_ZY": phi_ZY,  # Y→Z
            "phi_YZ": phi_YZ,  # Z→Y (reverse)
            "asym_XY": asym_XY,  # = phi_YX - phi_XY
            "asym_YZ": asym_YZ,  # = phi_ZY - phi_YZ
            "phi_YX_signed": phi_YX_signed,
            "phi_ZY_signed": phi_ZY_signed,
            "dir_XY": dir_XY,
            "dir_YZ": dir_YZ,
            "corr_XY": corr_XY,
            "corr_YZ": corr_YZ,
            "corr_ZX": corr_ZX,
            "sign_XY": sign_XY,
            "sign_YZ": sign_YZ,
            "sign_ZX": sign_ZX,
            
            # --- Values based on the original labeling (A, B, C); for reference ---
            "phi_BA": phi_BA,
            "phi_AB": phi_AB,
            "phi_CB": phi_CB,
            "phi_BC": phi_BC,
            "asym_AB": asym_AB,
            "asym_BC": asym_BC,
            "corr_AB": corr_AB,
            "corr_BC": corr_BC,
            "corr_CA": corr_CA,
            
            # Precompute --- edgeInfo ---
            "edges_raw": int(len(edges_raw)),
            "edges_pruned": int(len(edges_pruned))
        }
    except Exception as e:
        return {"triplet": args, "error": str(e), "keep": False}





# =========================
# neighbor場＆TopKneighbor
# =========================


def _kernel_weights(dist, kernel="inverse_square", param=None, eps=1e-6):
    """
    Distance-decay weights w(d) for spatial gene-field construction.

    kernel : 'inverse_square' (default; w = 1/(d^2+eps)), 'inverse' (1/(d+eps)),
             'exp' (exp(-d/lambda)), 'gaussian' (exp(-d^2/(2 sigma^2))),
             'none' (no spatial aggregation; handled by the caller).
    param  : decay length lambda (exp) or sigma (gaussian) in microns.
             Defaults to 20.0 um when None.
    """
    dist = np.asarray(dist, dtype=float)
    if kernel == "inverse_square":
        return 1.0 / (dist**2 + eps)
    if kernel == "inverse":
        return 1.0 / (dist + eps)
    if kernel == "exp":
        lam = 20.0 if param is None else float(param)
        return np.exp(-dist / lam)
    if kernel == "gaussian":
        sig = 20.0 if param is None else float(param)
        return np.exp(-(dist**2) / (2.0 * sig * sig))
    if kernel == "none":
        return np.zeros_like(dist)
    raise ValueError("unknown field kernel: %r" % kernel)


def _precompute_fields_for_markers(df_aug, markers, field_k=50, field_radius=None,
                                   kernel="inverse_square", kernel_param=None):
    """
    Pre-compute inverse-square fields for each marker in a single batch.
    Returns: dict gene -> np.ndarray.
    Markers without corresponding columns are skipped with a warning.
    """
    import time
    t0 = time.time()
    n = len(df_aug)
    xy = df_aug[["x","y"]].to_numpy(dtype=float)
    tree = cKDTree(xy)
    fields = {}
    
    # Filter to markers that actually exist as columns
    valid_markers = []
    missing_markers = []
    for g in markers:
        col_name = f"gene_{g}"
        if col_name in df_aug.columns:
            valid_markers.append(g)
        else:
            missing_markers.append(g)
    
    if missing_markers:
        print(f"[WARNING] {len(missing_markers)} markers not found in df_aug (will skip): {missing_markers[:10]}{'...' if len(missing_markers) > 10 else ''}")
    
    print(f"[DEBUG] Starting field precomputation for {len(valid_markers)}/{len(markers)} valid markers... n={n}")
    
    if len(valid_markers) == 0:
        print("[ERROR] No valid markers found in df_aug!")
        return fields
    
    if kernel == "none":
        # no spatial aggregation: g'_i = g_i (own expression)
        for g in valid_markers:
            fields[g] = df_aug[f"gene_{g}"].to_numpy(dtype=float).copy()
        print(f"[DEBUG] Field precomputation (kernel=none) done for {len(fields)} markers.")
        return fields

    if field_radius is not None:
        nb_lists = tree.query_ball_point(xy, r=field_radius)
        for g in valid_markers:
            vals = df_aug[f"gene_{g}"].to_numpy(dtype=float)
            out = np.zeros(n, dtype=float)
            for i, nb in enumerate(nb_lists):
                if i in nb:
                    nb.remove(i)
                if not nb:
                    continue
                dist = np.sqrt(np.sum((xy[nb]-xy[i])**2, axis=1))
                w = _kernel_weights(dist, kernel, kernel_param)
                out[i] = np.sum(vals[nb]*w)
            fields[g] = out
    else:
        k = min(field_k+1, n)
        d, idx = tree.query(xy, k=k, workers=-1)
        for g in valid_markers:
            vals = df_aug[f"gene_{g}"].to_numpy(dtype=float)
            out = np.zeros(n, dtype=float)
            for i in range(n):
                nei = idx[i]
                m = (nei != i)
                nei = nei[m]; dd = d[i][m]
                if len(nei) == 0:
                    continue
                w = _kernel_weights(dd, kernel, kernel_param)
                out[i] = np.sum(vals[nei]*w)
            fields[g] = out
    
    print(f"[DEBUG] Field precomputation completed. Computed: {len(fields)} markers. elapsed={time.time()-t0:.2f}s")
    return fields

    

def _load_anchor_genes_from_model_dir(MODEL_DIR, rel="gene_panels/gene_panel_markers.txt"):
    """
    Load the anchor-gene panel from within MODEL_DIR.
    Returns the list of genes if found; otherwise returns None.
    """
    p = Path(MODEL_DIR) / rel
    if not p.exists():
        print(f"[WARN] Anchor panel not found: {p}")
        return None
    
    genes = []
    with open(p, "r") as f:
        for line in f:
            g = line.strip()
            if g:
                genes.append(g)
    
    print(f"[INFO] Loaded {len(genes)} anchor genes from: {str(p)}")
    return genes
    

def _select_topk_neighbors_by_corr(fields, anchors, candidates, topk=20):
    """
    For each anchor gene A, return the top-k candidate genes ranked by
    |correlation| with A.
    fields: dict gene -> np.ndarray (same length n)
    """
    neighbors_for_A = {}
    missing = 0
    for A in anchors:
        if A not in fields:
            missing += 1
            continue
        fA = fields[A]
        nbs = []
        for g in candidates:
            if g == A or g not in fields:
                continue
            v = fields[g]
            if v.size < 3 or np.allclose(v, v[0]) or np.allclose(fA, fA[0]):
                c = 0.0
            else:
                C = np.corrcoef(fA, v)
                c = float(abs(C[0,1]))
                # Add --- NaN handling ---
                if not np.isfinite(c):
                    c = 0.0
            nbs.append((c, g))
        if nbs:
            nbs.sort(key=lambda t: t[0], reverse=True)
            neighbors_for_A[A] = [g for _, g in nbs[:topk]]
        else:
            neighbors_for_A[A] = []
    if missing:
        print(f"[WARN] anchors missing in fields: {missing}")
    return neighbors_for_A



def _select_topk_neighbors_by_corr_sparse(fields, anchors, candidates, topk=20, 
                                          min_expressed_cells=50,
                                          min_coexpressed_cells=20):
    """
    [Recommended] Neighbor-gene selection designed for sparse single-cell data.
    
    Handles highly sparse matrices (e.g., 94% zeros):
    1. Exclude genes with too few expressing cells.
    2. Compute correlation using only cells with non-zero expression
       (eliminates distortion from excessive zeros).
    3. Weight correlations by the number of co-expressing cells.
    
    Parameters:
    -----------
    fields : dict
        Mapping: gene name -> np.ndarray (expression vector)
    anchors : list
        List of anchor genes.
    candidates : list
        List of candidate genes.
    topk : int
        Number of genes to return for each anchor.
    min_expressed_cells : int
        Minimum number of expressing cells required for a gene
        (recommended: ~5% of total cells).
    min_coexpressed_cells : int
        Minimum number of co-expressing cells needed to compute correlation
        (recommended: ≥20).
    
    Returns:
    --------
    dict : {anchor_gene: [list of selected gene names]}
    """
    neighbors_for_A = {}
    missing = 0
    filtered_low_expr = 0
    filtered_low_coexpr = 0
    
    for A in anchors:
        if A not in fields:
            missing += 1
            continue
        
        fA = fields[A]
        expressed_A = fA > 0
        n_expressed_A = expressed_A.sum()
        
        # Check the number of expressing cells for the anchor gene
        if n_expressed_A < min_expressed_cells:
            print(f"[WARN] {A} has too few expressing cells ({n_expressed_A} < {min_expressed_cells})")
            neighbors_for_A[A] = []
            continue
        
        nbs = []
        for g in candidates:
            if g == A or g not in fields:
                continue
            
            v = fields[g]
            expressed_g = v > 0
            n_expressed_g = expressed_g.sum()
            
            # Check the number of expressing cells for the candidate gene
            if n_expressed_g < min_expressed_cells:
                filtered_low_expr += 1
                continue
            
            # Count the number of co-expressing cells
            coexpressed = expressed_A & expressed_g
            n_coexpressed = coexpressed.sum()
            
            # Skip if the number of co-expressing cells is insufficient
            if n_coexpressed < min_coexpressed_cells:
                filtered_low_coexpr += 1
                continue
            
            # Compute correlation using only cells that express either gene
            nonzero_mask = expressed_A | expressed_g
            if nonzero_mask.sum() < 3:
                c = 0.0
            else:
                fA_nonzero = fA[nonzero_mask]
                v_nonzero = v[nonzero_mask]
                
                # Check variance
                if np.allclose(fA_nonzero, fA_nonzero[0]) or np.allclose(v_nonzero, v_nonzero[0]):
                    c = 0.0
                else:
                    C = np.corrcoef(fA_nonzero, v_nonzero)
                    c = float(abs(C[0,1]))
            
            # Score = correlation × co-expression ratio (higher co-expression → more reliable)
            coexpr_ratio = n_coexpressed / min(n_expressed_A, n_expressed_g)
            score = c * coexpr_ratio
            
            nbs.append((score, g))
        
        # Sort by score
        if nbs:
            nbs.sort(key=lambda t: t[0], reverse=True)
            neighbors_for_A[A] = [g for _, g in nbs[:topk]]
        else:
            neighbors_for_A[A] = []
    
    # Output statistics
    if missing:
        print(f"[WARN] anchors missing in fields: {missing}")
    if filtered_low_expr > 0:
        print(f"[INFO] Excluded due to insufficient expressing cells: {filtered_low_expr} gene pairs")
    if filtered_low_coexpr > 0:
        print(f"[INFO] Excluded due to insufficient co-expressing cells: {filtered_low_coexpr} gene pairs")
    
    return neighbors_for_A



def detect_repressive_relationships(fields, anchors, candidates, 
                                     topk=20,
                                     min_expressed_cells=50,
                                     min_target_baseline=0.3):
    """
    Detect repressive relationships between gene expression profiles.
    
    Rather than simple negative correlation, this function searches for pairs
    that satisfy the following conditions:
    1. The target gene (B) has a baseline population of cells in which it is
       normally expressed.
    2. Within that population, when the putative repressor (A) is expressed,
       the expression of B decreases.
    
    Strategy:
    - Identify cells in which B is normally expressed (B-expressing cells).
    - Within that subset of cells, compute the correlation between A and B.
    - If a negative correlation is observed, it is treated as evidence of repression.
    
    Parameters
    ----------
    fields : dict
        Mapping from gene name to np.ndarray of expression values.
    anchors : list
        List of candidate repressor genes.
    candidates : list
        List of candidate target genes.
    topk : int
        Number of genes to return for each anchor.
    min_expressed_cells : int
        Minimum number of cells in which a gene must be expressed.
    min_target_baseline : float
        Minimum baseline expression rate for the target gene (fraction of cells
        that must express the gene).
    
    Returns
    -------
    dict
        Dictionary of the form {repressor_gene: [(target_gene, score, detail_info), ...]}.
    """
    repression_results = {}
    
    for A in anchors:
        if A not in fields:
            continue
        
        fA = fields[A]
        n_cells = len(fA)
        expressed_A = fA > 0
        n_expressed_A = expressed_A.sum()
        
        if n_expressed_A < min_expressed_cells:
            print(f"[WARN] {A} has too few expressing cells ({n_expressed_A} < {min_expressed_cells})")
            repression_results[A] = []
            continue
        
        candidates_results = []
        
        for B in candidates:
            if B == A or B not in fields:
                continue
            
            fB = fields[B]
            expressed_B = fB > 0
            n_expressed_B = expressed_B.sum()
            
            # Check whether target gene B has sufficient baseline expression
            baseline_rate = n_expressed_B / n_cells
            if baseline_rate < min_target_baseline:
                continue
            
            # Method 1: evaluate A–B relationship within B-expressing cells
            # This tests whether A represses B specifically in cells where B is normally expressed
            B_expressing_cells = expressed_B
            if B_expressing_cells.sum() < 30:
                continue
            
            fA_in_B_cells = fA[B_expressing_cells]
            fB_in_B_cells = fB[B_expressing_cells]
            
            # Check that within this subset there are enough cells with A on vs A off
            A_in_B_expressed = fA_in_B_cells > 0
            n_A_on = A_in_B_expressed.sum()
            n_A_off = (~A_in_B_expressed).sum()
            
            if n_A_on < 10 or n_A_off < 10:
                # Insufficient variation in A expression pattern
                continue
            
            # Correlation between A and B within the B-expressing subpopulation
            if len(fA_in_B_cells) > 3 and not np.allclose(fA_in_B_cells, fA_in_B_cells[0]):
                corr_within_B = np.corrcoef(fA_in_B_cells, fB_in_B_cells)[0,1]
            else:
                corr_within_B = 0.0
            
            # Method 2: compare B expression when A is on vs off
            B_when_A_on = fB_in_B_cells[A_in_B_expressed]
            B_when_A_off = fB_in_B_cells[~A_in_B_expressed]
            
            mean_B_when_A_on = B_when_A_on.mean()
            mean_B_when_A_off = B_when_A_off.mean()
            
            # Suppression score: whether B decreases when A is expressed
            if mean_B_when_A_off > 0:
                fold_change = mean_B_when_A_on / mean_B_when_A_off
                suppression_score = 1 - fold_change  # Positive value indicates suppression
            else:
                suppression_score = 0
            
            # Report only when multiple pieces of evidence for suppression exist
            # 1. Negative correlation AND 2. B decreases when A is expressed
            if corr_within_B < -0.2 and suppression_score > 0.2:
                info = {
                    'corr_within_B_cells': corr_within_B,
                    'fold_change': fold_change,
                    'B_when_A_on_mean': mean_B_when_A_on,
                    'B_when_A_off_mean': mean_B_when_A_off,
                    'n_B_cells_with_A': n_A_on,
                    'n_B_cells_without_A': n_A_off,
                    'baseline_B_rate': baseline_rate
                }
                
                # Combined score (consider both negative correlation and reduction in expression level)
                combined_score = abs(corr_within_B) * suppression_score
                
                candidates_results.append((combined_score, B, info))
        
        # Sort by score
        if candidates_results:
            candidates_results.sort(key=lambda t: t[0], reverse=True)
            repression_results[A] = candidates_results[:topk]
        else:
            repression_results[A] = []
    
    return repression_results



def merge_activation_and_repression(neighbors_for_A_pro, neighbors_for_A_rep, 
                                     add_symbols=True):
    """
    Merge dictionaries of activation and repression relationships
    
    Parameters:
    -----------
    neighbors_for_A_pro : dict
        Activation relationships {anchor: [genes...]}
    neighbors_for_A_rep : dict
        Repression relationships {anchor: [genes...]} or {anchor: [(score, gene, info), ...]}
    add_symbols : bool
        True: append (+) and (-) to gene names
        False: simply concatenate without symbols
    
    Returns:
    --------
    dict: merged dictionary {anchor: [genes...]}
    """
    neighbors_for_A = {}
    
    # Get all anchors
    all_anchors = set(neighbors_for_A_pro.keys()) | set(neighbors_for_A_rep.keys())
    
    for anchor in all_anchors:
        genes = []
        
        # Add activation relationships
        if anchor in neighbors_for_A_pro:
            if add_symbols:
                genes.extend([f"{g}(+)" for g in neighbors_for_A_pro[anchor]])
            else:
                genes.extend(neighbors_for_A_pro[anchor])
        
        # Add repression relationships
        if anchor in neighbors_for_A_rep:
            rep_genes = neighbors_for_A_rep[anchor]
            
            # Determine whether it is a list of tuples or a list of strings
            if rep_genes and isinstance(rep_genes[0], tuple):
                # Format: (score, gene, info)
                gene_names = [g for _, g, _ in rep_genes]
            else:
                # Simple list of gene names
                gene_names = rep_genes
            
            if add_symbols:
                genes.extend([f"{g}(-)" for g in gene_names])
            else:
                genes.extend(gene_names)
        
        neighbors_for_A[anchor] = genes
    
    return neighbors_for_A






def augment_cells_by_local_duplication(
    df_all_classes, width, height, Lev, MODEL_DIR,
    all_markers=None, scale_ratio=4.0, jitter_px=5.0,
    include_original=True, power_scale=1.0, 
    min_cells_per_label=4, seed=1234
):
    """
    Duplicate (synthesize) detected seed cells with the same label into their neighborhood,
    assign expression vectors from the true scRNA bank, and return them.
    
    Parameters
    ----------
    df_all_classes : pd.DataFrame
        Assumed to include "x", "y", "pred", "prob" and softmax columns (prob_<label>)
    width, height : int
        Image width and height (px)
    Lev : dict
        Contains {"labels": [...]} and is used to convert integer pred → label name
    MODEL_DIR : str/Path
        Directory expected to contain ai_label_profiles/cells_expression_with_classification.csv
    all_markers : list[str] or None
        Genes to use (HGNC symbols). If None, use all numeric columns in the bank
    scale_ratio : float
        Multiplicative factor for total cell count. e.g., 4.0 → synthesize 3× the seeds for a total of 4×
    jitter_px : float
        Radius (px) for scattering around the seed
    include_original : bool
        True: return including seeds / False: synthesized cells only
    power_scale : float
        Exponent scaling factor for softmax probabilities.
        > 1.0 increases assignment to pred (sharpening),
        1.0 keeps original probabilities, < 1.0 flattens them
    min_cells_per_label : int
        Minimum number of cells per label (to avoid qhullError)
    seed : int
        Random seed
    
    Returns
    -------
    df_aug : pd.DataFrame
        Extended table including "x","y","pred","assigned_label","assigned_label_prob","assigned_cell_id",
        and gene_{SYMBOL} columns
    """
    import re
    from collections import Counter
    rng = np.random.default_rng(seed)
    
    # --- Convert pred from integer → label name (if available) ---
    if "pred" in df_all_classes.columns and isinstance(Lev, dict) and "labels" in Lev:
        flag_list = Lev["labels"].tolist()
        def _to_name(x):
            try:
                i = int(x)
                if 0 <= i < len(flag_list):
                    return flag_list[i]
            except Exception:
                pass
            return str(x)
        df_all = df_all_classes.copy()
        df_all.loc[:, "pred"] = df_all["pred"].map(_to_name)
    else:
        df_all = df_all_classes.copy()
    
    # --- Exclude based on exception rules ---
    exclude_keys = ("non-cellular", "off-target", "mini_deviation")
    mask_keep = ~df_all["pred"].astype(str).str.lower().str.contains(
        "|".join([re.escape(k) for k in exclude_keys]), na=False
    )
    seed_df = df_all.loc[mask_keep].reset_index(drop=True)

    if len(seed_df) == 0:
        print("[WARN] No seeds after exclusion; returning empty frame.")
        return seed_df.copy()
    
    # --- Normalize label ---
    def _norm_label(s):
        return str(s).strip().lower().replace(" ", "_")
    
    seed_df["__label_norm__"] = seed_df["pred"].map(_norm_label)
    
    # --- Identify softmax probability columns ---
    prob_cols = [c for c in seed_df.columns if c.startswith("prob_")]
    print(f"[INFO] Found {len(prob_cols)} probability columns: {prob_cols[:5]}...")  # ★diagnostic
    
    if len(prob_cols) == 0:
        print("[WARN] No prob_<label> columns found; falling back to pred only.")
        use_softmax = False
    else:
        use_softmax = True
        # Extract and normalize label names from prob_ columns
        label_from_prob = {c: _norm_label(c.replace("prob_", "", 1)) for c in prob_cols}
        print(f"[INFO] Label mapping sample: {list(label_from_prob.items())[:3]}")  # ★diagnostic
    
    # --- Check effect of power_scale ---
    print(f"[INFO] Using power_scale={power_scale}")  # ★diagnostic
    
    # --- Load scRNA bank ---
    profiles_dir = Path(MODEL_DIR) / "ai_label_profiles"
    bank_csv = profiles_dir / "cells_expression_with_classification.csv"
    bank = pd.read_csv(bank_csv, index_col=0)
    if "ai_classification" not in bank.columns:
        raise RuntimeError("cells_expression_with_classification.csv is missing the 'ai_classification' column.")
    bank["__label_norm__"] = bank["ai_classification"].map(_norm_label)
    
    # Identify expression columns
    expr_cols_all = [
        c for c in bank.columns
        if c not in {"ai_classification", "__label_norm__"} and pd.api.types.is_numeric_dtype(bank[c])
    ]
    if all_markers is None:
        use_markers = expr_cols_all
    else:
        up = {c.upper(): c for c in expr_cols_all}
        use_markers = [g for g in all_markers if g.upper() in up]
        if len(use_markers) < 3:
            raise ValueError("all_markers must contain at least 3 genes present in scRNA bank.")
    expr_cols = [{c.upper(): c for c in expr_cols_all}[g.upper()] for g in use_markers]
    
    # Label → row indices
    bank_pos_index = bank.groupby("__label_norm__", sort=False).indices
    bank_expr_array = bank[expr_cols].to_numpy(dtype=np.float32)
    bank_index_array = bank.index.to_numpy()
    
    # --- Plan number of synthetic cells ---
    n_seed = len(seed_df)
    if scale_ratio <= 1.0:
        n_synth_total = 0
    else:
        n_synth_total = int(np.floor(n_seed * (scale_ratio - 1.0)))
    
    per = np.full(n_seed, n_synth_total // n_seed, dtype=int)
    per[: (n_synth_total % n_seed)] += 1
    
    out_rows = []
    
    def _one_bank_sample(lbl_norm):
        cands = bank_pos_index.get(lbl_norm, np.array([], dtype=int))
        if cands.size == 0:
            non_empty = [idx for idx, arr in bank_pos_index.items() if len(arr) > 0]
            if not non_empty:
                raise RuntimeError("scRNA bank is empty.")
            lbl_norm = rng.choice(non_empty)
            cands = bank_pos_index[lbl_norm]
        pos = int(rng.choice(cands))
        return lbl_norm, pos
    
    def _sample_in_disc(cx, cy, radius):
        u = rng.random()
        theta = rng.random() * 2.0 * np.pi
        r = radius * np.sqrt(u)
        x = cx + r * np.cos(theta)
        y = cy + r * np.sin(theta)
        x = float(min(max(x, 0.0), float(width)  - 1.0))
        y = float(min(max(y, 0.0), float(height) - 1.0))
        return x, y
    
    # ★★★ Diagnostic counters ★★★
    match_count = 0
    total_count = 0
    sample_diagnostics = []
    
    def _sample_label_from_softmax(row, debug_first=False):
        """
        Apply power scaling + thresholding to increase assignment certainty
        """
        if not use_softmax:
            return row["__label_norm__"], 1.0
        
        # Exclusion keywords
        exclude_keywords = {"non-cellular", "off-target", "mini_deviation", "necrosis"}
        
        # Extract probabilities (skip excluded labels)
        probs = []
        labels = []
        for col in prob_cols:
            lbl = label_from_prob[col]
            # exclusion check
            if any(kw in lbl for kw in exclude_keywords):
                continue
            p = float(row[col])
            if p > 0:
                probs.append(p)
                labels.append(lbl)
        
        if len(probs) == 0:
            return row["__label_norm__"], 1.0
        
        probs = np.array(probs)
        pred_lbl = row["__label_norm__"]
        
        # ★Diagnostic information (only for first few)
        if debug_first:
            if pred_lbl in labels:
                pred_idx = labels.index(pred_lbl)
                pred_prob_orig = probs[pred_idx]
            else:
                pred_prob_orig = 0.0
        
        # Apply power scaling
        probs_scaled = np.power(probs, power_scale)
        probs_scaled = probs_scaled / probs_scaled.sum()
        
        # ★Threshold check: if pred-label probability is above threshold, use it
        pred_threshold = 0.35  # Default ~60% (adjustable)
        
        if pred_lbl in labels:
            pred_idx = labels.index(pred_lbl)
            pred_prob = probs_scaled[pred_idx]
            
            # ★Diagnostic information
            if debug_first:
                sample_diagnostics.append({
                    "pred_label": pred_lbl,
                    "prob_original": pred_prob_orig,
                    "prob_scaled": pred_prob,
                    "will_use_pred": pred_prob >= pred_threshold,
                    "all_probs_orig": dict(zip(labels, probs)),
                    "all_probs_scaled": dict(zip(labels, probs_scaled))
                })
            
            # If above threshold, definitively use pred
            if pred_prob >= pred_threshold:
                return pred_lbl, pred_prob
        else:
            # If pred label is not among candidates (rare)
            if debug_first:
                sample_diagnostics.append({
                    "pred_label": pred_lbl,
                    "prob_original": 0.0,
                    "prob_scaled": 0.0,
                    "will_use_pred": False,
                    "note": "pred_label not in candidates"
                })
        
        # If below threshold, sample
        idx = rng.choice(len(labels), p=probs_scaled)
        selected_label = labels[idx]
        selected_prob = float(probs_scaled[idx])
        
        return selected_label, selected_prob
    
    # --- First stage: normal generation ---
    for i, row in seed_df.iterrows():
        # Collect diagnostic information only for the first 5 entries
        debug_this = (i < 5)
        
        # Sample label from softmax
        lbl_norm, prob = _sample_label_from_softmax(row, debug_first=debug_this)
        lbl_norm, pos = _one_bank_sample(lbl_norm)
        expr_vals = bank_expr_array[pos]
        
        # ★Diagnostic: match count
        pred_lbl = row["__label_norm__"]
        if lbl_norm == pred_lbl:
            match_count += 1
        total_count += 1
        
        base = {
            "x": float(row["x"]),
            "y": float(row["y"]),
            "pred": str(row["pred"]),
            "assigned_label": lbl_norm,
            "assigned_label_prob": prob,
            "assigned_cell_id": str(bank_index_array[pos]),
        }
        for g, v in zip(use_markers, expr_vals):
            base[f"gene_{g.upper()}"] = float(v)
        if include_original:
            out_rows.append(base)
        
        # --- Synthesis ---
        for _ in range(per[i]):
            x_new, y_new = _sample_in_disc(base["x"], base["y"], jitter_px)
            lbl_norm2, prob2 = _sample_label_from_softmax(row)
            lbl_norm2, pos2 = _one_bank_sample(lbl_norm2)
            expr_vals2 = bank_expr_array[pos2]
            
            # ★Diagnostic: match count
            if lbl_norm2 == pred_lbl:
                match_count += 1
            total_count += 1
            
            rec = {
                "x": x_new,
                "y": y_new,
                "pred": base["pred"],
                "assigned_label": lbl_norm2,
                "assigned_label_prob": prob2,
                "assigned_cell_id": str(bank_index_array[pos2]),
            }
            for g, v in zip(use_markers, expr_vals2):
                rec[f"gene_{g.upper()}"] = float(v)
            out_rows.append(rec)
    
    # ★Diagnostic: print sample info
    if sample_diagnostics:
        print("\n[DIAGNOSTIC] Sample probability transformations:")
        for i, diag in enumerate(sample_diagnostics[:3]):
            print(f"\n  Sample {i+1}:")
            print(f"    Pred label: {diag['pred_label']}")
            print(f"    Original prob for pred: {diag['prob_original']:.4f}")
            print(f"    Scaled prob for pred: {diag['prob_scaled']:.4f}")
            print(f"    Top 3 original probs: {sorted(diag['all_probs_orig'].items(), key=lambda x: -x[1])[:3]}")
            print(f"    Top 3 scaled probs: {sorted(diag['all_probs_scaled'].items(), key=lambda x: -x[1])[:3]}")
    
    # ★Diagnostic: print match rate
    match_rate = 100.0 * match_count / total_count if total_count > 0 else 0.0
    print(f"\n[DIAGNOSTIC] Assignment match rate (before min_cells adjustment): {match_count}/{total_count} ({match_rate:.2f}%)")
    
    # --- DataFrame construction (first stage) ---
    df_aug = pd.DataFrame(out_rows)
    
    # --- Second stage: ensure minimum number of cells per label ---
    if min_cells_per_label > 0:
        label_counts = Counter(df_aug["assigned_label"])
        labels_to_augment = {
            lbl: max(0, min_cells_per_label - cnt) 
            for lbl, cnt in label_counts.items() 
            if cnt < min_cells_per_label
        }
        
        if labels_to_augment:
            print(f"[INFO] Augmenting {len(labels_to_augment)} labels to meet min_cells_per_label={min_cells_per_label}")
            additional_rows = []
            
            for lbl_norm, needed in labels_to_augment.items():
                existing = df_aug[df_aug["assigned_label"] == lbl_norm]
                if len(existing) == 0:
                    continue
                
                for _ in range(needed):
                    base_cell = existing.iloc[rng.integers(0, len(existing))]
                    x_new, y_new = _sample_in_disc(
                        base_cell["x"], base_cell["y"], jitter_px * 1.5
                    )
                    lbl_norm2, pos2 = _one_bank_sample(lbl_norm)
                    expr_vals2 = bank_expr_array[pos2]
                    
                    rec = {
                        "x": x_new,
                        "y": y_new,
                        "pred": base_cell["pred"],
                        "assigned_label": lbl_norm,
                        "assigned_label_prob": base_cell["assigned_label_prob"],
                        "assigned_cell_id": str(bank_index_array[pos2]),
                    }
                    for g, v in zip(use_markers, expr_vals2):
                        rec[f"gene_{g.upper()}"] = float(v)
                    additional_rows.append(rec)
            
            if additional_rows:
                df_additional = pd.DataFrame(additional_rows)
                df_aug = pd.concat([df_aug, df_additional], ignore_index=True)
                print(f"[INFO] Added {len(additional_rows)} cells to ensure minimum label counts")
    
    return df_aug



# =========================
# Stable parallel version
# =========================
_bootstrap_worker_state: Dict[str, Any] = {}  # ← Add this

def _init_worker_bootstrap(df_aug_shared, all_markers_shared, triplet_specs_shared,
                           fields_shared,  # ← inverse-square field
                           Q, bin_qmin, bin_qmax,
                           edge_strategy, edge_percentile, tau_edge,
                           topk_per_source, path_score_threshold, topK_save):
    """Initialize worker process (compatible with Stable version)"""
    _bootstrap_worker_state['df_aug'] = df_aug_shared
    _bootstrap_worker_state['all_markers'] = all_markers_shared
    _bootstrap_worker_state['triplet_specs'] = triplet_specs_shared
    _bootstrap_worker_state['fields'] = fields_shared
    _bootstrap_worker_state['Q'] = Q
    _bootstrap_worker_state['bin_qmin'] = bin_qmin
    _bootstrap_worker_state['bin_qmax'] = bin_qmax
    _bootstrap_worker_state['edge_strategy'] = edge_strategy
    _bootstrap_worker_state['edge_percentile'] = edge_percentile
    _bootstrap_worker_state['tau_edge'] = tau_edge
    _bootstrap_worker_state['topk_per_source'] = topk_per_source
    _bootstrap_worker_state['path_score_threshold'] = path_score_threshold
    _bootstrap_worker_state['topK_save'] = topK_save


def _worker_single_bootstrap(args):
    """
    Run a single bootstrap (using Stable version logic)
    Same evaluation method as _worker_triplet_eval
    """
    boot_id, seed, n_boot = args
    
    # Retrieve from worker state
    df_aug = _bootstrap_worker_state['df_aug']
    fields = _bootstrap_worker_state['fields']
    triplet_specs = _bootstrap_worker_state['triplet_specs']
    Q = _bootstrap_worker_state['Q']
    bin_qmin = _bootstrap_worker_state['bin_qmin']
    bin_qmax = _bootstrap_worker_state['bin_qmax']
    edge_strategy = _bootstrap_worker_state['edge_strategy']
    edge_percentile = _bootstrap_worker_state['edge_percentile']
    tau_edge = _bootstrap_worker_state['tau_edge']
    topk_per_source = _bootstrap_worker_state['topk_per_source']
    path_score_threshold = _bootstrap_worker_state['path_score_threshold']
    topK_save = _bootstrap_worker_state['topK_save']
    
    rng = np.random.RandomState(int(seed))
    
    # Resampling
    n_total = len(df_aug)
    idx = rng.choice(n_total, size=n_boot, replace=True)
    df_boot = df_aug.iloc[idx].reset_index(drop=True)
    
    # Jitter                 # <- unnecessary
    #jit = 0.5
    #df_boot = df_boot.copy()
    #df_boot["x"] = df_boot["x"].astype(float) + rng.normal(0, jit, size=len(df_boot))
    #df_boot["y"] = df_boot["y"].astype(float) + rng.normal(0, jit, size=len(df_boot))
    
    # ===== Extract fields corresponding to bootstrap sample =====
    fields_boot = {g: fields[g][idx] for g in fields}
    
    # ===== Helper functions same as Stable version (borrowed from _worker_triplet_eval) =====
    def _pair_corr_and_sign(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]; y = y[mask]
        if x.size < 3:
            return np.nan, 0.0
        if np.all(x == x[0]) or np.all(y == y[0]):
            return np.nan, 0.0
        r = np.corrcoef(x, y)[0, 1]
        if np.isnan(r):
            return np.nan, 0.0
        s = float(np.sign(r))
        return float(r), s
    
    def _sign_dir_from_discrete(X_src, X_dst):
        X_src = np.asarray(X_src, dtype=int)
        X_dst = np.asarray(X_dst, dtype=int)
        assert X_src.shape == X_dst.shape
        Qs = int(X_src.max()) + 1
        Qd = int(X_dst.max()) + 1
        n = X_src.size
        if n == 0:
            return None, 0.0
        
        mu_all = X_dst.mean()
        best_phi = -1.0
        best_dir = None
        for b in range(Qs):
            idx_b = (X_src == b)
            if not np.any(idx_b):
                continue
            p_all = np.bincount(X_dst, minlength=Qd).astype(float)
            p_all /= p_all.sum() if p_all.sum() > 0 else 1.0
            p_cond = np.bincount(X_dst[idx_b], minlength=Qd).astype(float)
            p_cond /= p_cond.sum() if p_cond.sum() > 0 else 1.0
            tv = 0.5 * np.abs(p_cond - p_all).sum()
            mu_cond = X_dst[idx_b].mean()
            dir_here = "promote" if mu_cond > mu_all else ("inhibit" if mu_cond < mu_all else "neutral")
            if tv > best_phi:
                best_phi = tv
                best_dir = dir_here
        
        sign = 1.0 if best_dir == "promote" else (-1.0 if best_dir == "inhibit" else 0.0)
        return best_dir, sign
    
    # ===== triplet evaluate =====
    rows = []
    
    for (A, B, C) in triplet_specs:
        try:
            fA = fields_boot[A]
            fB = fields_boot[B]
            fC = fields_boot[C]
            
            # Discretization (same as Stable version)
            (Aq, Bq, Cq), _ = _equal_width_discretize_common(
                [fA, fB, fC],
                Q=Q,
                qmin=bin_qmin,
                qmax=bin_qmax,
                jitter=1e-9,
                rng=None
            )
            
            # φ matrix (same as Stable version)
            phi_mat = _phi_matrix_triplet(Aq, Bq, Cq)
            
            # --- φ values based on original labeling (A, B, C) ---
            phi_BA = float(phi_mat.loc["gene_B", "gene_A"])
            phi_AB = float(phi_mat.loc["gene_A", "gene_B"])
            phi_CB = float(phi_mat.loc["gene_C", "gene_B"])
            phi_BC = float(phi_mat.loc["gene_B", "gene_C"])
            asym_AB = phi_BA - phi_AB
            asym_BC = phi_CB - phi_BC
            
            # Correlation based on original labeling
            corr_AB, sign_AB_orig = _pair_corr_and_sign(fA, fB)
            corr_BC, sign_BC_orig = _pair_corr_and_sign(fB, fC)
            corr_CA, sign_CA_orig = _pair_corr_and_sign(fC, fA)
            
            # --- Determine the best ordering (same as Stable version) ---
            score, chain = _best_chain_score(phi_mat)
            
            # Map chain to actual gene names
            gene_map = {'gene_A': A, 'gene_B': B, 'gene_C': C}
            best_chain_genes = tuple(gene_map[g] for g in chain)
            
            # Path score threshold check
            if score < path_score_threshold:
                continue
            
            # --- Evaluate using the best ordering (X, Y, Z) ---
            x, y, z = chain  # placeholder names
            X, Y, Z = best_chain_genes  # actual gene names
            
            # φ values for best ordering
            phi_YX = float(phi_mat.loc[y, x])
            phi_XY = float(phi_mat.loc[x, y])
            phi_ZY = float(phi_mat.loc[z, y])
            phi_YZ = float(phi_mat.loc[y, z])
            
            asym_XY = phi_YX - phi_XY
            asym_YZ = phi_ZY - phi_YZ
            
            # Continuous correlation for best ordering
            fX = fields_boot[X]
            fY = fields_boot[Y]
            fZ = fields_boot[Z]
            
            corr_XY, sign_XY = _pair_corr_and_sign(fX, fY)
            corr_YZ, sign_YZ = _pair_corr_and_sign(fY, fZ)
            corr_ZX, sign_ZX = _pair_corr_and_sign(fZ, fX)
            
            # Direction/sign based on discrete values for best ordering
            Xq = {A: Aq, B: Bq, C: Cq}[X]
            Yq = {A: Aq, B: Bq, C: Cq}[Y]
            Zq = {A: Aq, B: Bq, C: Cq}[Z]
            
            dir_XY, sign_XY_disc = _sign_dir_from_discrete(Xq, Yq)
            dir_YZ, sign_YZ_disc = _sign_dir_from_discrete(Yq, Zq)
            
            # Signed φ
            phi_YX_signed = phi_YX * sign_XY_disc
            phi_ZY_signed = phi_ZY * sign_YZ_disc
            
            # edgeInfo (optional: may be omitted for performance)
            # edges_raw = _edges_from_phi(phi_mat, strategy=edge_strategy, tau=tau_edge, 
            #                             perc=edge_percentile, topk_per_source=topk_per_source)
            # edges_pruned = _prune_phixer(edges_raw, phi_mat)
            
            rows.append({
                "A": A, "B": B, "C": C,
                "X": X, "Y": Y, "Z": Z,
                "score": float(score),
                "phi_YX": phi_YX,
                "phi_XY": phi_XY,
                "phi_ZY": phi_ZY,
                "phi_YZ": phi_YZ,
                "asym_XY": asym_XY,
                "asym_YZ": asym_YZ,
                "phi_YX_signed": phi_YX_signed,
                "phi_ZY_signed": phi_ZY_signed,
                "dir_XY": dir_XY,
                "dir_YZ": dir_YZ,
                "corr_XY": corr_XY,
                "corr_YZ": corr_YZ,
                "corr_ZX": corr_ZX,
                "sign_XY": sign_XY,
                "sign_YZ": sign_YZ,
                "sign_ZX": sign_ZX,
                # Original labeling (reference)
                "phi_BA": phi_BA,
                "phi_AB": phi_AB,
                "phi_CB": phi_CB,
                "phi_BC": phi_BC,
                "asym_AB": asym_AB,
                "asym_BC": asym_BC,
                "corr_AB": corr_AB,
                "corr_BC": corr_BC,
                "corr_CA": corr_CA,
            })
        
        except Exception as e:
            # Silently skip on error
            continue
    
    if len(rows) == 0:
        return {
            "boot_id": boot_id,
            "n_triplets": 0,
            "edge_count": 0,
            "mean_score": np.nan,
            "triplets": pd.DataFrame(),
            "edges": set()
        }
    
    df_trip = pd.DataFrame(rows).sort_values("score", ascending=False).head(topK_save)
    edges = set(map(tuple, df_trip[["Y","Z"]].astype(str).itertuples(index=False, name=None)))
    
    return {
        "boot_id": boot_id,
        "n_triplets": len(df_trip),
        "edge_count": len(edges),
        "mean_score": float(df_trip["score"].mean()),
        "triplets": df_trip,
        "edges": edges
    }


def scrna_mapping_bootstrap(
    img,
    df_all_classes,
    width,
    height,
    Lev,
    MODEL_DIR,
    MARKING_LIST,
    um_per_pixel,
    w,
    v,
    work_dir,
    markers=None,
    use_anchor_panel=True,
    field_k=30,            # Fine-tuning from 50 -> 30
    field_radius=None,
    Q=12,
    bin_qmin=0.01,
    bin_qmax=0.99,
    edge_strategy="percentile",
    edge_percentile=95,
    B=300,
    seed_master=1234,
    boot_id_start=1,
    tau_consensus=0.70,
    topK_save=8000,
    anchor_ratio=0.25,
    neighbor_topk=20,
    w_asym=0.7,            # Raised from 0.5 -> 0.7 to emphasize asymmetric components
    min_cells=50,
    bootstrap_frac=0.8,
    spatial_knn=16,
    score_triplet_func=None,
    representative_return_topN=8000,
    scale_ratio=3.0,
    jitter_px=40,
    include_original=True,
    power_scale=10.0,
    n_jobs=None,
    chunksize=1,
    maxtasksperchild=50,
    topk_per_source=None,  # ← Additional parameter
    tau_edge=0.02,         # ← Additional parameter
    path_score_threshold=0.20,  # ← Additional parameter
    # ===== Added: parameters for overlay =====
    max_overlays_total=500,
    max_overlays_per_anchor=50,
    # ===== Added: real-measured-expression bypass (Xenium / Visium HD) =====
    precomputed_aug_df=None,   # if given, use this as df_aug directly and skip
                               # scRNA profile mapping + cell augmentation
    anchor_genes=None,         # explicit anchor list (real data has no MODEL_DIR)
    # ===== Added: spatial-decay kernel for field construction (experiment C) =====
    field_kernel="inverse_square",   # 'inverse_square'|'inverse'|'exp'|'gaussian'|'none'
    field_kernel_param=None,         # lambda (exp) or sigma (gaussian) in microns
    ):
    """
    Parallelized bootstrap: Execute B bootstrap iterations in parallel.

    Real-data mode
    --------------
    When `precomputed_aug_df` is provided (a DataFrame with columns
    x, y, pred, prob, gene_<SYMBOL>, ... carrying REAL measured expression on
    REAL coordinates), the scRNA-seq -> cell probabilistic mapping and the
    local-duplication augmentation are BYPASSED: the frame is used as df_aug
    directly. All downstream stages (inverse-square fields, neighbourhood
    screening, signed phi-mixing, bootstrap consensus, GAM, PDR) are identical
    to the manuscript path. When `precomputed_aug_df` is None the behaviour is
    unchanged.
    """
    # ===== Save parameters with aliases (safety measure) =====
    n_bootstrap = B  # ← Save first

    # ===== Initialize pipeline statistics =====
    pipeline_stats = []
    
    def _record_stat(stage, description, n_genes=None, n_cells=None, n_pairs=None, n_triplets=None, n_edges=None, notes=""):
        """Record pipeline statistics"""
        stat = {
            "stage": stage,
            "description": description,
            "n_genes": int(n_genes) if n_genes is not None else None,
            "n_cells": int(n_cells) if n_cells is not None else None,
            "n_pairs": int(n_pairs) if n_pairs is not None else None,
            "n_triplets": int(n_triplets) if n_triplets is not None else None,
            "n_edges": int(n_edges) if n_edges is not None else None,
            "notes": str(notes) if notes else "",
        }
        pipeline_stats.append(stat)
    
    # ===== Clean up directories=====
    rep_dir = Path(work_dir) / "phi_reports"
    over_dir = Path(work_dir) / "overlays"
    over_null_dir = Path(work_dir) / "overlays_null"
    
    def clear_directory(directory):
        """Remove all files and subdirectories in directory"""
        if not directory.exists():
            return
        for item in directory.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                clear_directory(item)
                item.rmdir()
    
    clear_directory(rep_dir)
    clear_directory(over_dir)
    clear_directory(over_null_dir)
    
    rep_dir.mkdir(parents=True, exist_ok=True)
    over_dir.mkdir(parents=True, exist_ok=True)
    over_null_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[INFO] Cleaned up phi_reports and overlays directories")    
    
    # ===== Smart n_jobs determination =====
    if n_jobs is None:
        total_cores = os.cpu_count()
        
        if total_cores is None:
            n_jobs = 4  # Fallback
            print(f"[WARN] Could not detect CPU count, using n_jobs={n_jobs}")
        elif total_cores >= 32:
            # Large machine: use 75% (leave some room for the system)
            n_jobs = int(total_cores * 0.75)
        elif total_cores >= 16:
            # Medium machine: use 80%
            n_jobs = int(total_cores * 0.80)
        elif total_cores >= 8:
            # Small machine: use 85%
            n_jobs = int(total_cores * 0.85)
        else:
            # Very small machine: leave 1 core for the system
            n_jobs = max(1, total_cores - 1)
        
        print(f"[INFO] Auto-detected {total_cores} CPU cores, using n_jobs={n_jobs} ({n_jobs/total_cores*100:.0f}%)")
    else:
        # If explicitly specified
        total_cores = os.cpu_count()
        if total_cores:
            print(f"[INFO] Using specified n_jobs={n_jobs} (detected {total_cores} cores, {n_jobs/total_cores*100:.0f}%)")
        else:
            print(f"[INFO] Using specified n_jobs={n_jobs}")
    
    # ===== Initial setup (no changes) =====
    def _rng(seed): return np.random.RandomState(int(seed))
    
    rng = _rng(seed_master)
    if precomputed_aug_df is None:
        mean_df, std_df = _load_profiles(MODEL_DIR)
        all_genes_profiles = mean_df.columns.tolist()
    else:
        # real-data mode: gene universe comes from the gene_* columns
        mean_df = std_df = None
        all_genes_profiles = [c[len("gene_"):] for c in precomputed_aug_df.columns
                              if c.startswith("gene_")]
    
    _record_stat(1, "Initial profiles", n_genes=len(all_genes_profiles), 
        n_pairs=len(all_genes_profiles)*(len(all_genes_profiles)-1)//2)
    
    req_cols = {"x","y","pred","prob"}
    if not req_cols.issubset(set(df_all_classes.columns)):
        raise ValueError("df_all_classes must contain columns: x,y,pred,prob and prob_<label>...")
    
    if markers is None:
        all_markers = all_genes_profiles
    else:
        all_markers = [g for g in markers if g in all_genes_profiles]
    
    _record_stat(2, "Marker selection", n_genes=len(all_markers),
        n_pairs=len(all_markers)*(len(all_markers)-1)//2)
    
    if len(all_markers) < 3:
        raise ValueError("all_markers must contain at least 3 genes present in profiles.")
    
    print(f"[INFO] Initial markers from profiles: {len(all_markers)}")
    
    # ===== pred conversion and exclusion processing =====
    if "pred" in df_all_classes.columns and "labels" in Lev:
        FLAG_LIST = Lev["labels"].tolist()
        for i, FLAG_NAME in enumerate(FLAG_LIST):
            df_all_classes.loc[:, "pred"] = df_all_classes["pred"].where(
                df_all_classes["pred"] != i, FLAG_NAME
            )
    
    _record_stat(3, "Before cell filtering", n_genes=len(all_markers), 
        n_cells=len(df_all_classes),
        n_pairs=len(all_markers)*(len(all_markers)-1)//2)
    
    EXCLUDE_KEYS = ("non-cellular", "off-target", "mini_deviation")
    if "pred" in df_all_classes.columns:
        import re
        _pat = "|".join([re.escape(k) for k in EXCLUDE_KEYS])
        _mask_keep = ~df_all_classes["pred"].astype(str).str.lower().str.contains(_pat, na=False)
        removed = int((~_mask_keep).sum())
        if removed > 0:
            print(f"[INFO] Excluding {removed} rows by rule {EXCLUDE_KEYS}.")
        df_all_classes = df_all_classes.loc[_mask_keep].reset_index(drop=True)
    
    _record_stat(4, "After cell filtering", n_genes=len(all_markers),
        n_cells=len(df_all_classes),
        n_pairs=len(all_markers)*(len(all_markers)-1)//2,
        notes=f"Removed {removed} cells")
    
    # ===== Augment cells (skipped in real-data mode) =====
    if precomputed_aug_df is not None:
        df_aug = precomputed_aug_df.reset_index(drop=True).copy()
        print(f"[INFO] Real-data mode: using precomputed expression "
              f"({len(df_aug)} nodes), augmentation bypassed.")
    else:
        print(f"[INFO] Augmenting cells with scale_ratio={scale_ratio}...")
        df_aug = augment_cells_by_local_duplication(
            df_all_classes, width, height, 
            Lev=Lev, 
            MODEL_DIR=MODEL_DIR,
            all_markers=all_markers,
            scale_ratio=scale_ratio,
            jitter_px=jitter_px,
            include_original=include_original,
            power_scale=power_scale,
            seed=seed_master
        )
        print(f"[INFO] Augmented: {len(df_all_classes)} -> {len(df_aug)} cells")
    
    _record_stat(5, "After cell augmentation", n_genes=len(all_markers),
        n_cells=len(df_aug),
        n_pairs=len(all_markers)*(len(all_markers)-1)//2,
        notes=f"scale_ratio={scale_ratio}")
    
    # Filter to actually existing columns
    missing = [m for m in all_markers if f"gene_{m}" not in df_aug.columns]
    if missing:
        print(f"[WARN] {len(missing)} markers not found, excluding: {missing[:10]}")
        all_markers = [m for m in all_markers if f"gene_{m}" in df_aug.columns]
    
    if len(all_markers) < 3:
        raise ValueError(f"Too few valid markers: {len(all_markers)}")
    
    print(f"[INFO] Final markers: {len(all_markers)}")
    
    _record_stat(6, "Final markers (present in data)", n_genes=len(all_markers),
        n_cells=len(df_aug),
        n_pairs=len(all_markers)*(len(all_markers)-1)//2,
        notes=f"Excluded {len(missing)} missing markers" if missing else "")
    
    # ===== Same small sample adjustment as stable version =====
    n = len(df_aug)
    target_per_bin = 15
    
    Q_eff = max(3, min(Q, n // target_per_bin))
    field_k_eff = max(8, min(field_k, max(8, n // 6)))
    anchor_topk_eff = max(5, min(neighbor_topk, 20))
    edge_percentile_eff = 90 if n < 200 else edge_percentile
    
    print(f"[ADJUST] n={n}, field_k: {field_k} -> {field_k_eff}, "
          f"neighbor_topk: {neighbor_topk} -> {anchor_topk_eff}")
    
    # ===== Precompute inverse-square fields =====
    try:
        print(f"[INFO] Precomputing spatial fields (kernel={field_kernel}) "
              f"for {len(all_markers)} markers...")
        fields = _precompute_fields_for_markers(df_aug, all_markers, 
                                                 field_k=field_k_eff, 
                                                 field_radius=field_radius,
                                                 kernel=field_kernel,
                                                 kernel_param=field_kernel_param)
    except Exception as e:
        print(f"[ERROR] field computation failed: {e}")
        raise
    
    # ===== Determine anchor genes (same as Stable version) =====
    if anchor_genes is not None:
        # explicit anchors (real-data mode has no MODEL_DIR panel)
        anchors = [g for g in anchor_genes if g in all_markers]
        print(f"[INFO] Using {len(anchors)} explicit anchor genes "
              f"({len(anchor_genes)} requested).")
        if len(anchors) < 1:
            anchors = list(all_markers)
    elif use_anchor_panel:
        anchors_raw = _load_anchor_genes_from_model_dir(MODEL_DIR)
        if anchors_raw is None:
            anchors = list(all_markers)
        else:
            anchors = [g for g in anchors_raw if g in all_markers]
            print(f"[INFO] Anchors filtered: {len(anchors_raw)} → {len(anchors)}")
    else:
        anchors = list(all_markers)
    
    _record_stat(7, "Anchor genes", n_genes=len(anchors),
        n_pairs=len(anchors)*(len(all_markers)-1) if len(anchors) > 0 else 0,
        notes=f"From {len(anchors_raw) if 'anchors_raw' in locals() and anchors_raw else 'all'} candidates")
    
    # ===== Sparse-aware neighbor selection (same as Stable version) =====
    try:
        neighbors_for_A_pro = _select_topk_neighbors_by_corr_sparse(
            fields, anchors, all_markers, 
            topk=anchor_topk_eff, 
            min_expressed_cells=3, 
            min_coexpressed_cells=10
        )
        neighbors_for_A_rep = detect_repressive_relationships(
            fields, anchors, all_markers, 
            topk=anchor_topk_eff, 
            min_expressed_cells=10
        )
        neighbors_for_A = merge_activation_and_repression(
            neighbors_for_A_pro, 
            neighbors_for_A_rep,
            add_symbols=False
        )
        print(f"[INFO] Neighbor selection: anchors={len(anchors)}, "
              f"with_nonempty_neighbors={sum(1 for a in anchors if neighbors_for_A.get(a))}")
        
        n_anchor_with_neighbors = sum(1 for a in anchors if neighbors_for_A.get(a))
        total_neighbor_pairs = sum(len(neighbors_for_A.get(a, [])) for a in anchors)
        _record_stat(8, "Neighbor selection", n_genes=len(all_markers),
            n_pairs=total_neighbor_pairs,
            notes=f"{n_anchor_with_neighbors}/{len(anchors)} anchors with neighbors")
    
    except Exception as e:
        print(f"[ERROR] neighbor selection failed: {e}")
        raise
    
    # ===== Generate triplets =====
    triplet_specs = []
    for anchor_gene in anchors:
        nb = neighbors_for_A.get(anchor_gene, [])
        if len(nb) < 2: continue
        for gene_b, gene_c in combinations(nb, 2):
            triplet_specs.append((anchor_gene, gene_b, gene_c))
    
    print(f"[INFO] Triplet candidates: {len(triplet_specs)}")
    
    _record_stat(9, "Triplet candidates", 
        n_triplets=len(triplet_specs),
        notes=f"From {len(anchors)} anchors")
    
    # ===== Parallel execution =====
    #n_jobs = n_jobs or max(1, min(8, os.cpu_count()-1))
    n_total = len(df_aug)
    n_boot = max(min_cells, int(round(n_total * bootstrap_frac)))
    
    print(f"[INFO] Starting parallel bootstrap: B={n_bootstrap}, n_jobs={n_jobs}")
    
    from multiprocessing import get_context
    # Windows対応
    if sys.platform == "win32":
        ctx = get_context("spawn")
    else:
        ctx = get_context("fork")
    
    tasks = [(boot_id_start + i, seed_master + 1000 + boot_id_start + i, n_boot) 
             for i in range(n_bootstrap)]
    
    progress_rows = []
    edge_counts = {}
    triplet_cache = {}
    
    with ctx.Pool(
        processes=n_jobs,
        initializer=_init_worker_bootstrap,
        initargs=(
            df_aug, all_markers, triplet_specs,
            fields,  # ← inverse-square field
            Q_eff, bin_qmin, bin_qmax,
            edge_strategy, edge_percentile_eff, tau_edge,
            topk_per_source, path_score_threshold, topK_save
        ),
        maxtasksperchild=maxtasksperchild
    ) as pool:
        
        for i, result in enumerate(pool.imap_unordered(_worker_single_bootstrap, tasks, chunksize)):
            boot_id = result["boot_id"]
            
            progress_rows.append({
                "boot_id": boot_id,
                "n_triplets": result["n_triplets"],
                "edge_count": result["edge_count"],
                "mean_score": result["mean_score"],
            })
            
            for e in result["edges"]:
                edge_counts[e] = edge_counts.get(e, 0) + 1
            
            triplet_cache[boot_id] = result["triplets"]
            
            if (i+1) % 50 == 0:
                print(f"[PROGRESS] Bootstrap {i+1}/{n_bootstrap} completed")  # <- Modified
    
    print(f"[DONE] All {n_bootstrap} bootstrap rounds completed")  # <- Modified
    
    # ===== Calculate consensus edges (use n_bootstrap) =====
    threshold = ceil(tau_consensus * n_bootstrap)
    consensus_set = {e for e, c in edge_counts.items() if c >= threshold}
    
    # ===== Aggregate edge direction info and phi values =====
    edge_directions = {}  # key = (Y, Z), val = {"promote": count, "inhibit": count, "neutral": count}
    edge_phi_values = {}  # key = (Y, Z), val = [phi1, phi2, ...]
    
    for boot_id, df_trip in triplet_cache.items():
        if df_trip.empty:
            continue
        for idx, row in df_trip.iterrows():
            y, z = row["Y"], row["Z"]
            edge = (y, z)
            
            # Count directions
            direction = row.get("dir_YZ", "neutral")
            if edge not in edge_directions:
                edge_directions[edge] = {"promote": 0, "inhibit": 0, "neutral": 0}
            edge_directions[edge][direction] += 1
            
            # Collect phi values
            phi_zy_signed = row.get("phi_ZY_signed", None)  # phi in the Y→Z direction
            if phi_zy_signed is not None and not np.isnan(phi_zy_signed):
                if edge not in edge_phi_values:
                    edge_phi_values[edge] = []
                edge_phi_values[edge].append(float(phi_zy_signed))
    
    # ===== Select representative run (Jaccard similarity) =====
    best = None
    for boot_id, df_trip in triplet_cache.items():
        if df_trip.empty:
            continue
        eset = set(map(tuple, df_trip[["Y","Z"]].astype(str).itertuples(index=False, name=None)))
        jacc = 1.0 if (not eset and not consensus_set) else (
            len(eset & consensus_set) / float(len(eset | consensus_set)) if (eset or consensus_set) else 1.0
        )
        key = (jacc, -boot_id)
        if (best is None) or (key > best[0]):
            best = (key, boot_id)
    
    representative_boot_id = best[1] if best else int(boot_id_start)
    
    # ===== Multi-database reference loader =====
    print(f"[INFO] Loading reference databases for edge validation...")
    _ref_pairs = {}
    
    def _load_edges_csv(path, dbname):
        try:
            df = pd.read_csv(path)
            df["source"] = df["source"].astype(str).str.strip().str.upper()
            df["target"] = df["target"].astype(str).str.strip().str.upper()
            _ref_pairs[dbname] = set(zip(df["source"], df["target"]))
            print(f"[OK] Loaded {dbname}: {len(_ref_pairs[dbname]):,} edges from {path}")
        except Exception as e:
            print(f"[WARN] Failed to load {dbname}: {e}")
            _ref_pairs[dbname] = set()
    
    # Load databases
    # WORK_DIR = project_root/output/example_patch
    # → project_root = two levels above WORK_DIR
    root_dir = Path(work_dir).resolve().parents[1]
    db_root  = root_dir / "data" / "database"

    _load_edges_csv(db_root / "RegNetwork" / "regnetwork_human_tf_target.csv", "RegNetwork")
    _load_edges_csv(db_root / "CytoSig"    / "cytosig_from_matrix_edges.csv", "CytoSig")
    _load_edges_csv(db_root / "CytReg"     / "cytreg_human_tf_target.csv",    "CytReg")
    _load_edges_csv(db_root / "Reactome"   / "reactome_ppi_hgnc.csv",         "Reactome")
    
    def _in_reg(a, b):
        """
        Determine whether a→b exists in any of the reference databases (merged across all DBs)
        """
        key = (str(a).strip().upper(), str(b).strip().upper())
        for db, pairs in _ref_pairs.items():
            if key in pairs:
                return True
        return False
    
    # Add ===== Create representative run DataFrame =====
    conflict_threshold = 0.35  # Conflict if both promote and inhibit are ≥35%
    consensus_edges_list = []
    
    for (y, z), cnt in edge_counts.items():
        # Aggregate directional information
        dirs = edge_directions.get((y, z), {"promote": 0, "inhibit": 0, "neutral": 0})
        total = sum(dirs.values())
        consensus_dir = max(dirs, key=dirs.get) if total > 0 else "neutral"
        
        promote_ratio = dirs["promote"] / total if total > 0 else 0.0
        inhibit_ratio = dirs["inhibit"] / total if total > 0 else 0.0
        neutral_ratio = dirs["neutral"] / total if total > 0 else 0.0
        
        is_ambiguous = (promote_ratio >= conflict_threshold and inhibit_ratio >= conflict_threshold)
        
        # Statistics of phi values
        phi_values = edge_phi_values.get((y, z), [])
        if len(phi_values) > 0:
            phi_mean = float(np.mean(phi_values))
            phi_median = float(np.median(phi_values))
            phi_std = float(np.std(phi_values))
            phi_min = float(np.min(phi_values))
            phi_max = float(np.max(phi_values))
            phi_abs_mean = float(np.mean(np.abs(phi_values)))
        else:
            phi_mean = phi_median = phi_std = phi_min = phi_max = phi_abs_mean = np.nan
        
        consensus_edges_list.append({
            "Y": y,
            "Z": z,
            "pi": cnt / float(n_bootstrap),
            "count": int(cnt),
            "B": int(n_bootstrap),
            
            # Directional consistency
            "dir_consensus": "ambiguous" if is_ambiguous else consensus_dir,
            "promote_ratio": round(promote_ratio, 4),
            "inhibit_ratio": round(inhibit_ratio, 4),
            "neutral_ratio": round(neutral_ratio, 4),
            "promote_count": int(dirs["promote"]),
            "inhibit_count": int(dirs["inhibit"]),
            "neutral_count": int(dirs["neutral"]),
            
            # Strength statistics
            "phi_mean": round(phi_mean, 4) if not np.isnan(phi_mean) else None,
            "phi_median": round(phi_median, 4) if not np.isnan(phi_median) else None,
            "phi_std": round(phi_std, 4) if not np.isnan(phi_std) else None,
            "phi_min": round(phi_min, 4) if not np.isnan(phi_min) else None,
            "phi_max": round(phi_max, 4) if not np.isnan(phi_max) else None,
            "phi_abs_mean": round(phi_abs_mean, 4) if not np.isnan(phi_abs_mean) else None,
        })
    
    df_support = pd.DataFrame(consensus_edges_list)\
        .sort_values(["pi", "count"], ascending=[False, False])\
        .reset_index(drop=True)
    
    df_rep_trip = triplet_cache[representative_boot_id].head(representative_return_topN).copy()
    
    _record_stat(10, "Representative triplets evaluated", 
        n_triplets=len(triplet_cache[representative_boot_id]),
        notes=f"boot_id={representative_boot_id}, top {len(df_rep_trip)} saved")
    
    df_progress = pd.DataFrame(progress_rows).sort_values("boot_id").reset_index(drop=True)
    
    # Regenerate cell data for representative run
    seed_rep = int(seed_master + 1000 + representative_boot_id)
    rng_rep = np.random.RandomState(seed_rep)
    idx_rep = rng_rep.choice(len(df_aug), size=n_boot, replace=True)
    df_rep_mapped = df_aug.iloc[idx_rep].reset_index(drop=True).copy()
    #jit = 0.5            <- unnecessary jitter
    #df_rep_mapped["x"] = df_rep_mapped["x"].astype(float) + rng_rep.normal(0, jit, size=len(df_rep_mapped))
    #df_rep_mapped["y"] = df_rep_mapped["y"].astype(float) + rng_rep.normal(0, jit, size=len(df_rep_mapped))
    
    
    print(f"[DONE] Representative boot_id: {representative_boot_id}")
    
    # ===== Add DB-matching columns to df_rep_trip (original specification) =====
    print(f"[INFO] Adding database validation columns to representative_triplets...")
    df_rep_trip["RegNetwork_XY"] = df_rep_trip.apply(lambda r: _in_reg(r["X"], r["Y"]), axis=1)
    df_rep_trip["RegNetwork_YX"] = df_rep_trip.apply(lambda r: _in_reg(r["Y"], r["X"]), axis=1)
    df_rep_trip["RegNetwork_YZ"] = df_rep_trip.apply(lambda r: _in_reg(r["Y"], r["Z"]), axis=1)
    df_rep_trip["RegNetwork_ZY"] = df_rep_trip.apply(lambda r: _in_reg(r["Z"], r["Y"]), axis=1)
    
    # Add ===== Add DB-matching columns to df_support (both directions) =====
    print(f"[INFO] Adding database validation columns to edge support tables...")
    df_support["RegNetwork_YZ"] = df_support.apply(lambda r: _in_reg(r["Y"], r["Z"]), axis=1)
    df_support["RegNetwork_ZY"] = df_support.apply(lambda r: _in_reg(r["Z"], r["Y"]), axis=1)
    
    # Calculate consensus_edges is extracted from df_support
    df_consensus = df_support[df_support["pi"] >= tau_consensus].copy()
    
    # ===== Precision calculation (common function) =====
    def _ratio_counts(df, col):
        """True ratio in a column"""
        if col not in df.columns:
            return 0.0, 0, 0
        true_count = int(df[col].fillna(False).sum())
        total_count = int(df[col].notna().sum())
        ratio = (true_count / total_count) if total_count > 0 else 0.0
        return ratio, true_count, total_count
    
    # ===== 1. Precision Summary of Representative Triplets =====
    print(f"[INFO] Calculating precision for representative triplets...")
    
    r_xy, t_xy, n_xy = _ratio_counts(df_rep_trip, "RegNetwork_XY")
    r_yx, t_yx, n_yx = _ratio_counts(df_rep_trip, "RegNetwork_YX")
    r_yz, t_yz, n_yz = _ratio_counts(df_rep_trip, "RegNetwork_YZ")
    r_zy, t_zy, n_zy = _ratio_counts(df_rep_trip, "RegNetwork_ZY")
    
    precision_xy_yx_ratio = (r_xy / (r_xy + r_yx)) if (r_xy + r_yx) > 0 else 0.0
    precision_yz_zy_ratio = (r_yz / (r_yz + r_zy)) if (r_yz + r_zy) > 0 else 0.0
    precision_xy_yx_count = (t_xy / (t_xy + t_yx)) if (t_xy + t_yx) > 0 else 0.0
    precision_yz_zy_count = (t_yz / (t_yz + t_zy)) if (t_yz + t_zy) > 0 else 0.0
    
    triplet_precision_summary = pd.DataFrame([{
        "metric": "RegNetwork_direction_precision",
        "XY_true_ratio": round(r_xy, 6), "XY_true_count": t_xy, "XY_total": n_xy,
        "YX_true_ratio": round(r_yx, 6), "YX_true_count": t_yx, "YX_total": n_yx,
        "precision_XY_over_YX_ratio": round(precision_xy_yx_ratio, 6),
        "precision_XY_over_YX_count": round(precision_xy_yx_count, 6),
        "YZ_true_ratio": round(r_yz, 6), "YZ_true_count": t_yz, "YZ_total": n_yz,
        "ZY_true_ratio": round(r_zy, 6), "ZY_true_count": t_zy, "ZY_total": n_zy,
        "precision_YZ_over_ZY_ratio": round(precision_yz_zy_ratio, 6),
        "precision_YZ_over_ZY_count": round(precision_yz_zy_count, 6),
    }])
    
    # ===== 2. Precision Summary of Consensus Edges =====
    print(f"[INFO] Calculating precision for consensus edges...")
    
    n_consensus = len(df_consensus)
    
    # Only Y→Z vs Z→Y (consensus edges are edges, so no XY)
    r_yz_c, t_yz_c, n_yz_c = _ratio_counts(df_consensus, "RegNetwork_YZ")
    r_zy_c, t_zy_c, n_zy_c = _ratio_counts(df_consensus, "RegNetwork_ZY")
    
    precision_yz_zy_ratio_c = (r_yz_c / (r_yz_c + r_zy_c)) if (r_yz_c + r_zy_c) > 0 else 0.0
    precision_yz_zy_count_c = (t_yz_c / (t_yz_c + t_zy_c)) if (t_yz_c + t_zy_c) > 0 else 0.0
    
    consensus_precision_summary = pd.DataFrame([{
        "metric": "RegNetwork_direction_precision",
        "YZ_true_ratio": round(r_yz_c, 6), "YZ_true_count": t_yz_c, "YZ_total": n_consensus,
        "ZY_true_ratio": round(r_zy_c, 6), "ZY_true_count": t_zy_c, "ZY_total": n_consensus,
        "precision_YZ_over_ZY_ratio": round(precision_yz_zy_ratio_c, 6),
        "precision_YZ_over_ZY_count": round(precision_yz_zy_count_c, 6),
    }])
    
    # Backed by DB in at least one direction
    n_backed = int((df_consensus["RegNetwork_YZ"] | df_consensus["RegNetwork_ZY"]).sum())
    
    print(f"[INFO] Consensus edges backed by databases:")
    print(f"       Y->Z: {t_yz_c}/{n_consensus} ({r_yz_c*100:.1f}%)")
    print(f"       Z->Y: {t_zy_c}/{n_consensus} ({r_zy_c*100:.1f}%)")
    print(f"       Precision (Y->Z vs Z->Y): {precision_yz_zy_count_c:.4f}")
    _pct_backed = (n_backed / n_consensus * 100.0) if n_consensus else 0.0
    print(f"       Either direction: {n_backed}/{n_consensus} ({_pct_backed:.1f}%)")
    print(f"[DONE] Consensus edges (tau={tau_consensus}): {n_consensus}")

    # ===== Consensus triplet aggregation =====
    
    # 1) Count occurrences, directional info, and phi values
    triplet_counts = {}  # key = (X, Y, Z), val = count
    triplet_directions_xy = {}  # key = (X, Y, Z), val = {"promote": count, ...}
    triplet_directions_yz = {}
    triplet_phi_xy = {}  # key = (X, Y, Z), val = [phi1, phi2, ...]
    triplet_phi_yz = {}
    
    for boot_id, df_trip in triplet_cache.items():
        if df_trip.empty:
            continue
        for idx, row in df_trip.iterrows():
            triplet = (row["X"], row["Y"], row["Z"])
            triplet_counts[triplet] = triplet_counts.get(triplet, 0) + 1
            
            # XY direction
            dir_xy = row.get("dir_XY", "neutral")
            if triplet not in triplet_directions_xy:
                triplet_directions_xy[triplet] = {"promote": 0, "inhibit": 0, "neutral": 0}
            triplet_directions_xy[triplet][dir_xy] += 1
            
            phi_yx = row.get("phi_YX_signed", None)
            if phi_yx is not None and not np.isnan(phi_yx):
                if triplet not in triplet_phi_xy:
                    triplet_phi_xy[triplet] = []
                triplet_phi_xy[triplet].append(float(phi_yx))
            
            # YZ direction
            dir_yz = row.get("dir_YZ", "neutral")
            if triplet not in triplet_directions_yz:
                triplet_directions_yz[triplet] = {"promote": 0, "inhibit": 0, "neutral": 0}
            triplet_directions_yz[triplet][dir_yz] += 1
            
            phi_zy = row.get("phi_ZY_signed", None)
            if phi_zy is not None and not np.isnan(phi_zy):
                if triplet not in triplet_phi_yz:
                    triplet_phi_yz[triplet] = []
                triplet_phi_yz[triplet].append(float(phi_zy))
    
    # 2) Consensus determination
    triplet_threshold = ceil(tau_consensus * n_bootstrap)
    conflict_threshold = 0.35
    
    consensus_triplets_list = []
    for (x, y, z), cnt in triplet_counts.items():
        if cnt < triplet_threshold:
            continue
        
        # Aggregate XY direction
        dirs_xy = triplet_directions_xy.get((x, y, z), {"promote": 0, "inhibit": 0, "neutral": 0})
        total_xy = sum(dirs_xy.values())
        consensus_dir_xy = max(dirs_xy, key=dirs_xy.get) if total_xy > 0 else "neutral"
        
        promote_ratio_xy = dirs_xy["promote"] / total_xy if total_xy > 0 else 0.0
        inhibit_ratio_xy = dirs_xy["inhibit"] / total_xy if total_xy > 0 else 0.0
        is_ambiguous_xy = (promote_ratio_xy >= conflict_threshold and inhibit_ratio_xy >= conflict_threshold)
        
        # XY phi statistics
        phi_xy_values = triplet_phi_xy.get((x, y, z), [])
        if len(phi_xy_values) > 0:
            phi_xy_mean = float(np.mean(phi_xy_values))
            phi_xy_median = float(np.median(phi_xy_values))
            phi_xy_std = float(np.std(phi_xy_values))
        else:
            phi_xy_mean = phi_xy_median = phi_xy_std = np.nan
        
        # Aggregate YZ direction
        dirs_yz = triplet_directions_yz.get((x, y, z), {"promote": 0, "inhibit": 0, "neutral": 0})
        total_yz = sum(dirs_yz.values())
        consensus_dir_yz = max(dirs_yz, key=dirs_yz.get) if total_yz > 0 else "neutral"
        
        promote_ratio_yz = dirs_yz["promote"] / total_yz if total_yz > 0 else 0.0
        inhibit_ratio_yz = dirs_yz["inhibit"] / total_yz if total_yz > 0 else 0.0
        is_ambiguous_yz = (promote_ratio_yz >= conflict_threshold and inhibit_ratio_yz >= conflict_threshold)
        
        # YZ phi statistics
        phi_yz_values = triplet_phi_yz.get((x, y, z), [])
        if len(phi_yz_values) > 0:
            phi_yz_mean = float(np.mean(phi_yz_values))
            phi_yz_median = float(np.median(phi_yz_values))
            phi_yz_std = float(np.std(phi_yz_values))
        else:
            phi_yz_mean = phi_yz_median = phi_yz_std = np.nan
        
        consensus_triplets_list.append({
            "X": x, "Y": y, "Z": z,
            "count": cnt,
            "pi": cnt / float(n_bootstrap),
            
            # XY direction
            "dir_XY_consensus": "ambiguous" if is_ambiguous_xy else consensus_dir_xy,
            "dir_XY_promote_ratio": round(promote_ratio_xy, 4),
            "dir_XY_inhibit_ratio": round(inhibit_ratio_xy, 4),
            "phi_XY_mean": round(phi_xy_mean, 4) if not np.isnan(phi_xy_mean) else None,
            "phi_XY_median": round(phi_xy_median, 4) if not np.isnan(phi_xy_median) else None,
            "phi_XY_std": round(phi_xy_std, 4) if not np.isnan(phi_xy_std) else None,
            
            # YZ direction
            "dir_YZ_consensus": "ambiguous" if is_ambiguous_yz else consensus_dir_yz,
            "dir_YZ_promote_ratio": round(promote_ratio_yz, 4),
            "dir_YZ_inhibit_ratio": round(inhibit_ratio_yz, 4),
            "phi_YZ_mean": round(phi_yz_mean, 4) if not np.isnan(phi_yz_mean) else None,
            "phi_YZ_median": round(phi_yz_median, 4) if not np.isnan(phi_yz_median) else None,
            "phi_YZ_std": round(phi_yz_std, 4) if not np.isnan(phi_yz_std) else None,
        })
    
    df_consensus_triplets = pd.DataFrame(consensus_triplets_list)\
        .sort_values(["pi", "count"], ascending=[False, False])\
        .reset_index(drop=True)
    
    print(f"[INFO] Consensus triplets (pi>={tau_consensus:.2f}): {len(df_consensus_triplets)}")
    
    _record_stat(11, "Consensus triplets", 
        n_triplets=len(df_consensus_triplets),
        notes=f"pi>={tau_consensus:.2f}, from {len(triplet_counts)} unique")
    
    # 3) Match against known DBs (for triplets, check both directions X→Y and Y→Z)
    if not df_consensus_triplets.empty:
        df_consensus_triplets["RegNetwork_XY"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["X"], r["Y"]), axis=1
        )
        df_consensus_triplets["RegNetwork_YX"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["Y"], r["X"]), axis=1
        )
        df_consensus_triplets["RegNetwork_YZ"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["Y"], r["Z"]), axis=1
        )
        df_consensus_triplets["RegNetwork_ZY"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["Z"], r["Y"]), axis=1
        )
        # ★ For converged: also check X↔Z against DB
        df_consensus_triplets["RegNetwork_XZ"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["X"], r["Z"]), axis=1
        )
        df_consensus_triplets["RegNetwork_ZX"] = df_consensus_triplets.apply(
            lambda r: _in_reg(r["Z"], r["X"]), axis=1
        )
    
    # 4) Precision summary (directional hits at the triplet level)
    r_xy_t, t_xy_t, n_xy_t = _ratio_counts(df_consensus_triplets, "RegNetwork_XY")
    r_yx_t, t_yx_t, n_yx_t = _ratio_counts(df_consensus_triplets, "RegNetwork_YX")
    r_yz_t, t_yz_t, n_yz_t = _ratio_counts(df_consensus_triplets, "RegNetwork_YZ")
    r_zy_t, t_zy_t, n_zy_t = _ratio_counts(df_consensus_triplets, "RegNetwork_ZY")
    
    precision_xy_over_yx_ratio = (r_xy_t / (r_xy_t + r_yx_t)) if (r_xy_t + r_yx_t) > 0 else 0.0
    precision_xy_over_yx_count = (t_xy_t / (t_xy_t + t_yx_t)) if (t_xy_t + t_yx_t) > 0 else 0.0
    precision_yz_over_zy_ratio = (r_yz_t / (r_yz_t + r_zy_t)) if (r_yz_t + r_zy_t) > 0 else 0.0
    precision_yz_over_zy_count = (t_yz_t / (t_yz_t + t_zy_t)) if (t_yz_t + t_zy_t) > 0 else 0.0
    
    consensus_triplet_precision = pd.DataFrame([{
        "metric": "RegNetwork_direction_precision_triplet",
        "XY_true_ratio": round(r_xy_t, 6), "XY_true_count": t_xy_t, "XY_total": n_xy_t,
        "YX_true_ratio": round(r_yx_t, 6), "YX_true_count": t_yx_t, "YX_total": n_yx_t,
        "precision_XY_over_YX_ratio": round(precision_xy_over_yx_ratio, 6),
        "precision_XY_over_YX_count": round(precision_xy_over_yx_count, 6),
        "YZ_true_ratio": round(r_yz_t, 6), "YZ_true_count": t_yz_t, "YZ_total": n_yz_t,
        "ZY_true_ratio": round(r_zy_t, 6), "ZY_true_count": t_zy_t, "ZY_total": n_zy_t,
        "precision_YZ_over_ZY_ratio": round(precision_yz_over_zy_ratio, 6),
        "precision_YZ_over_ZY_count": round(precision_yz_over_zy_count, 6),
        "triplet_consensus_count": int(len(df_consensus_triplets)),
    }])
    
    #consensus_triplet_precision_csv = rep_dir / "consensus_triplet_precision_summary.csv"
    #tmp_csv_ct = rep_dir / (consensus_triplet_precision_csv.name + ".tmp")
    #consensus_triplet_precision.to_csv(tmp_csv_ct, index=False)
    #os.replace(tmp_csv_ct, consensus_triplet_precision_csv)
    #print(f"[SAVED] Consensus triplet precision summary: {consensus_triplet_precision_csv}")
    
    
    
    # ===== overlaygenerate =====
    print(f"[INFO] Generating overlays for DB-backed triplets...")
    
    # Allow only those with RegNetwork_XY or RegNetwork_YZ equal to True
    # Prepare both OR and AND
    mask_any_true  = df_rep_trip["RegNetwork_XY"].fillna(False) | df_rep_trip["RegNetwork_YZ"].fillna(False)
    mask_both_true = df_rep_trip["RegNetwork_XY"].fillna(False) & df_rep_trip["RegNetwork_YZ"].fillna(False)
    
    ok_set = set(zip(
        df_rep_trip.loc[mask_any_true, "X"],
        df_rep_trip.loc[mask_any_true, "Y"],
        df_rep_trip.loc[mask_any_true, "Z"],
    ))
    print(f"[INFO] Number of triplets allowed for overlay (XY or YZ True): {len(ok_set)} / {len(df_rep_trip)}")
    
    # Fallback (if ok_set is empty, allow based on score only)
    if len(ok_set) == 0:
        print("[WARN] No DB-backed triplets; falling back to score-only gating for overlay.")
        ok_set = set(zip(
            df_rep_trip["X"],
            df_rep_trip["Y"],
            df_rep_trip["Z"],
        ))
    
    ok_set_both = set(zip(
        df_rep_trip.loc[mask_both_true, "X"].astype(str).str.upper(),
        df_rep_trip.loc[mask_both_true, "Y"].astype(str).str.upper(),
        df_rep_trip.loc[mask_both_true, "Z"].astype(str).str.upper(),
    ))
    print(f"[INFO] Number of both_true (XY & YZ True):   {len(ok_set_both)} / {len(df_rep_trip)}")
    
    # Subfolder for both_true (create only when applicable)
    if len(ok_set_both) > 0:
        both_dir = over_dir / "both_true"
        both_dir.mkdir(parents=True, exist_ok=True)
    
    # Filter overlay candidates by ok_set
    ok_triplets = df_rep_trip[mask_any_true].copy()
    
    # Limit number of saved overlays
    ok_triplets = ok_triplets.head(max_overlays_total)
    
    # Anchor-wise counters
    saved_per_anchor = {}
    saved_total = 0
    saved_both = 0
    
    # Background colors (3-color multicolor)
    color_seq = [
        (0.05, 0.10, 0.95),  # Red (BGR)
        (0.10, 0.95, 0.10),  # Green
        (0.95, 0.10, 0.05),  # Blue
    ]
    
    for idx, row in ok_triplets.iterrows():
        if saved_total >= max_overlays_total:
            break
        
        X, Y, Z = row["X"], row["Y"], row["Z"]
        
        # Per-anchor limit
        if saved_per_anchor.get(X, 0) >= max_overlays_per_anchor:
            continue
        
        # Triplet DataFrame (using fields)
        df_trip_overlay = pd.DataFrame({
            "x": df_rep_mapped["x"].to_numpy(),
            "y": df_rep_mapped["y"].to_numpy(),
            "gene_X": fields[X][idx_rep],
            "gene_Y": fields[Y][idx_rep],
            "gene_Z": fields[Z][idx_rep],
        })
        
        # Minimum point check (for Qhull prevention)
        xy = df_trip_overlay[["x","y"]].to_numpy()
        mask_finite = np.isfinite(xy).all(axis=1)
        xy = xy[mask_finite]
        if xy.shape[0] < 4:
            continue
        xy_unique = np.unique(xy, axis=0)
        if xy_unique.shape[0] < 4:
            continue
        
        # Output path
        out_png = str(over_dir / f"{X}_{Y}_{Z}.png")
        
        # Direction info
        dir_XY = row.get("dir_XY", "neutral")
        dir_YZ = row.get("dir_YZ", "neutral")
        phi_YX_signed = row.get("phi_YX_signed", None)
        phi_ZY_signed = row.get("phi_ZY_signed", None)
        
        params = {
            "stream_enable": True,
            "relations": {
                "dir_XY": dir_XY,
                "dir_YZ": dir_YZ,
                "phi_XY_signed": phi_YX_signed,
                "phi_YZ_signed": phi_ZY_signed,
            },
        }
        
        # 背景画像（3色マルチカラー）
        try:
            trip_img = multicolor_ihc(img, df_rep_mapped, work_dir,
                                      gene_list=[X, Y, Z],
                                      color_sequence=color_seq,
                                      return_image=True)
            
            ok = render_bundle_overlay(
                trip_img, df_trip_overlay, ("gene_X","gene_Y","gene_Z"), out_png,
                params=params,
                use_field_columns=False,
                patch_width=w
            )
            
            if ok:
                saved_total += 1
                saved_per_anchor[X] = saved_per_anchor.get(X, 0) + 1
                
                # If both are True, also copy to the subfolder
                key = (str(X).upper(), str(Y).upper(), str(Z).upper())
                if key in ok_set_both:
                    dst = str(both_dir / f"{X}_{Y}_{Z}.png")
                    try:
                        shutil.copyfile(out_png, dst)
                        saved_both += 1
                    except Exception as e:
                        print(f"[WARN] Failed to copy to both_true: {e}")
        
        except Exception as e:
            print(f"[WARN] Overlay failed for {X}->{Y}->{Z}: {e}")
            continue
    
    print(f"[INFO] Rendered {saved_total} overlays")
    if saved_both > 0:
        print(f"[INFO] Copied {saved_both} to both_true subfolder")
    
    # ===== True progress (convergence of cumulative consensus edges) =====
    print(f"[INFO] Calculating convergence progress...")
    
    convergence_rows = []
    cumulative_edge_counts = {}
    
    # Sort by bootstrap ID and compute cumulative counts
    sorted_boot_ids = sorted(triplet_cache.keys())
    
    for idx, boot_id in enumerate(sorted_boot_ids):
        df_trip = triplet_cache[boot_id]
        
        if df_trip.empty:
            continue
        
        # Edges in this round
        edges = set(map(tuple, df_trip[["Y","Z"]].astype(str).itertuples(index=False, name=None)))
        
        # Cumulative count
        for e in edges:
            cumulative_edge_counts[e] = cumulative_edge_counts.get(e, 0) + 1
        
        # Number of consensus edges at this point (after rounds 1 to idx+1)
        rounds_so_far = idx + 1
        threshold_now = ceil(tau_consensus * rounds_so_far)
        consensus_now = sum(1 for cnt in cumulative_edge_counts.values() if cnt >= threshold_now)
        
        # Total number of edges
        total_edges_now = len(cumulative_edge_counts)
        
        convergence_rows.append({
            "rounds_completed": rounds_so_far,
            "boot_id": boot_id,
            "total_unique_edges": total_edges_now,
            "consensus_edges": consensus_now,
            "consensus_ratio": round(consensus_now / total_edges_now, 4) if total_edges_now > 0 else 0.0,
        })
    
    df_convergence = pd.DataFrame(convergence_rows)
    
    # ===== Save files =====
    rep_dir = Path(work_dir) / "phi_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Support info for all edges
    all_edges_csv = rep_dir / "all_edges_support.csv"
    df_support.to_csv(all_edges_csv, index=False)
    print(f"[SAVED] All edges support ({len(df_support)} unique edges): {all_edges_csv}")
    
    _record_stat(12, "All unique edges", n_edges=len(df_support))
    _record_stat(13, "Consensus edges", n_edges=n_consensus,
        notes=f"pi>={tau_consensus:.2f}, {n_backed} DB-backed")
    
    # 2. consensusedge
    consensus_csv = rep_dir / "consensus_edges.csv"
    df_consensus.to_csv(consensus_csv, index=False)
    print(f"[SAVED] Consensus edges (pi>={tau_consensus:.2f}): {consensus_csv} ({len(df_consensus)} edges)")
    
    # 3. Consensus Edges Precision Summary
    consensus_precision_csv = rep_dir / "consensus_precision_summary.csv"
    tmp_csv = rep_dir / (consensus_precision_csv.name + ".tmp")
    consensus_precision_summary.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, consensus_precision_csv)
    print(f"[SAVED] Consensus precision summary: {consensus_precision_csv}")
    
    # Added: 3.5. Consensus Triplets
    consensus_triplets_csv = rep_dir / "consensus_triplets.csv"
    df_consensus_triplets.to_csv(consensus_triplets_csv, index=False)
    print(f"[SAVED] Consensus triplets (pi>={tau_consensus:.2f}): {consensus_triplets_csv} ({len(df_consensus_triplets)} triplets)")
    
    # Added: 3.6. Consensus Triplet Precision Summary
    consensus_triplet_precision_csv = rep_dir / "consensus_triplet_precision_summary.csv"
    tmp_csv_ct = rep_dir / (consensus_triplet_precision_csv.name + ".tmp")
    consensus_triplet_precision.to_csv(tmp_csv_ct, index=False)
    os.replace(tmp_csv_ct, consensus_triplet_precision_csv)
    print(f"[SAVED] Consensus triplet precision summary: {consensus_triplet_precision_csv}")
        
    # 4. Representative triplets
    trip_csv = rep_dir / "representative_triplets.csv"
    df_rep_trip.to_csv(trip_csv, index=False)
    print(f"[SAVED] Representative triplets ({len(df_rep_trip)} triplets): {trip_csv}")
    
    # 5. Representative Triplets Precision Summary (atomic save)
    triplet_precision_csv = rep_dir / "triplet_precision_summary.csv"
    tmp_csv2 = rep_dir / (triplet_precision_csv.name + ".tmp")
    triplet_precision_summary.to_csv(tmp_csv2, index=False)
    os.replace(tmp_csv2, triplet_precision_csv)
    print(f"[SAVED] Triplet precision summary: {triplet_precision_csv}")
    
    # 6. Representative cell data
    cells_csv = rep_dir / "representative_mapped_cells.csv"
    df_rep_mapped.to_csv(cells_csv, index=False)
    print(f"[SAVED] Representative mapped cells ({len(df_rep_mapped)} cells): {cells_csv}")
    
    # Virtual multicolor IHC (optional)
    try:
        GENE_LIST = ["EPCAM", "CDX2", "CD8A", "MS4A1", "ITGAE", "CD68"]
        multicolor_ihc(img, df_rep_mapped, work_dir, GENE_LIST, w, v)
        print("[DEBUG] multicolor_ihc completed")
    except Exception as e:
        print(f"[WARN] multicolor_ihc failed: {e}")
    
    # 7. Independent results of each bootstrap round
    rounds_csv = rep_dir / "bootstrap_rounds_summary.csv"
    df_progress.to_csv(rounds_csv, index=False)
    print(f"[SAVED] Bootstrap rounds summary: {rounds_csv}")
    
    # 8. Convergence progress
    convergence_csv = rep_dir / "bootstrap_convergence.csv"
    df_convergence.to_csv(convergence_csv, index=False)
    print(f"[SAVED] Bootstrap convergence: {convergence_csv}")
    
    # 9. Summary JSON
    summary = {
        "representative_boot_id": int(representative_boot_id),
        "bootstrap_rounds": int(n_bootstrap),
        "tau_consensus": float(tau_consensus),
        "consensus_threshold_description": f"Edges appearing in >={tau_consensus*100:.0f}% of bootstrap rounds",
        
        # Edge statistics
        "total_unique_edges": int(len(df_support)),
        "consensus_edges_count": int(n_consensus),
        "consensus_edges_ratio": float(n_consensus / len(df_support)) if len(df_support) > 0 else 0.0,
        "consensus_edges_db_backed": int(n_backed),
        
        # Representative statistics
        "representative_triplets_count": int(len(df_rep_trip)),
        "representative_cells_count": int(len(df_rep_mapped)),
        "overlays_generated": int(saved_total),
        
        # Parameters
        "n_boot_per_round": int(n_boot),
        "seed_master": int(seed_master),
        "path_score_threshold": float(path_score_threshold),
    }
    
    # Save pipeline statistics
    df_pipeline_stats = pd.DataFrame(pipeline_stats)
    pipeline_stats_csv = rep_dir / "pipeline_statistics.csv"
    df_pipeline_stats.to_csv(pipeline_stats_csv, index=False)
    print(f"[SAVED] Pipeline statistics: {pipeline_stats_csv}")
    
    summary_json = rep_dir / "bootstrap_summary.json"
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVED] Summary: {summary_json}")
    
    # Display statistical information
    print(f"\n{'='*60}")
    print(f"Bootstrap Analysis Summary")
    print(f"{'='*60}")
    print(f"Total bootstrap rounds:     {n_bootstrap}")
    print(f"Representative boot ID:     {representative_boot_id}")
    print(f"Consensus threshold (tau):  {tau_consensus:.2f} ({tau_consensus*100:.0f}%)")
    print(f"")
    print(f"Edge Statistics:")
    _n_support = len(df_support)
    _cons_edge_pct = (n_consensus / _n_support * 100.0) if _n_support else 0.0
    _db_backed_pct = (n_backed / n_consensus * 100.0) if n_consensus else 0.0
    print(f"  - Total unique edges:     {_n_support}")
    print(f"  - Consensus edges:        {n_consensus} ({_cons_edge_pct:.1f}%)")
    print(f"  - DB-backed edges:        {n_backed} ({_db_backed_pct:.1f}%)")
    print(f"  - High confidence (pi>=0.8): {len(df_support[df_support['pi'] >= 0.8]) if _n_support else 0}")
    print(f"  - Medium confidence (0.7<=pi<0.8): {len(df_support[(df_support['pi'] >= 0.7) & (df_support['pi'] < 0.8)]) if _n_support else 0}")
    print(f"")
    print(f"Triplet Statistics:")
    _n_trip_all = len(triplet_counts)
    _cons_trip_pct = (len(df_consensus_triplets) / _n_trip_all * 100.0) if _n_trip_all else 0.0
    print(f"  - Total unique triplets:  {_n_trip_all}")
    print(f"  - Consensus triplets:     {len(df_consensus_triplets)} ({_cons_trip_pct:.1f}%)")
    print(f"")
    print(f"Convergence:")
    if len(df_convergence) > 0:
        # Display milestones every 50 rounds
        milestones = [50, 100, 150, 200, 250, 300]
        for m in milestones:
            if m <= len(df_convergence):
                row = df_convergence.iloc[m-1]
                print(f"  - After {m:3d} rounds: {int(row['consensus_edges']):3d} consensus edges ({row['consensus_ratio']:.3f})")
    print(f"")
    print(f"Representative Round:")
    print(f"  - Triplets evaluated:     {len(df_rep_trip)}")
    print(f"  - Cells in sample:        {len(df_rep_mapped)}")
    print(f"  - Overlays generated:     {saved_total}")
    print(f"{'='*60}")
    print(f"All results saved to: {rep_dir}")
    print(f"Overlays saved to: {over_dir}")
    print(f"{'='*60}\n")
    
    result = {
        "triplets": df_consensus_triplets,
        "edges": df_consensus,              # ← df_support rather than threshold-passed
        "edges_all": df_support,            # All unique edges before thresholding (convenient)
        "rep_triplets": df_rep_trip,
        "rep_cells": df_rep_mapped,         # For GAM, tau + coordinates + gene_* included as-is
        "convergence": df_convergence,
        "pipeline_stats": df_pipeline_stats,
        "summary": summary,
        "paths": {
            "dir": str(rep_dir),
            "consensus_edges_csv": str(consensus_csv),
            "consensus_triplets_csv": str(consensus_triplets_csv),
            "rep_cells_csv": str(cells_csv),
            "rep_triplets_csv": str(trip_csv),
        },
    }
    return result




# ===============================
# 0) Utilities
# ===============================

def _as_float_array(a):
    """Safely convert to NumPy float array (replace NaN/inf with 0)"""
    x = np.asarray(a, dtype=float)
    np.nan_to_num(x, copy=False)
    return x

def _block_bootstrap_indices(n: int, K: int = 40, B: int = 100, rng: Optional[int] = 42) -> List[np.ndarray]:
    """
    Return index arrays for block bootstrap while preserving pseudo-time ordering.
    n: number of observations (after sorting by tau)
    K: number of blocks
    B: number of bootstrap iterations
    """
    r = np.random.default_rng(rng)
    blocks = np.array_split(np.arange(n), K)
    boots = []
    for _ in range(B):
        choice = r.integers(0, K, size=K)
        boots.append(np.concatenate([blocks[i] for i in choice]))
    return boots

# ===============================
# 1) Generate/ensure tau from df_expr
# ===============================

def ensure_tau_from_df_expr(
    df_expr: pd.DataFrame,
    gene_prefix: str = "gene_",
    anchor_gene_for_orientation: Optional[str] = None,
    force_recompute: bool = False
) -> pd.DataFrame:
    """
    Ensure that df_expr contains a 'tau' column.
    - If tau already exists and force_recompute=False, do nothing
    - Otherwise, compute PC1 of columns starting with gene_ and scale to 0–1 as tau
    - If anchor_gene_for_orientation is given and the correlation is negative,
      invert tau (0–1 → 1–0)
    """
    df = df_expr.copy()
    if ("tau" in df.columns) and (not force_recompute):
        # Respect existing tau
        tau = _as_float_array(df["tau"].values)
    else:
        # Extract only gene_ columns
        gene_cols = [c for c in df.columns if c.startswith(gene_prefix)]
        if len(gene_cols) < 3:
            raise ValueError("Not enough gene columns to compute pseudotime. Need >=3 gene_ columns or provide 'tau'.")
        X = _as_float_array(df[gene_cols].values)
        pca = PCA(n_components=1, random_state=0)
        pc1 = pca.fit_transform(X).ravel()
        # Scale to 0–1
        pmin, pmax = float(np.min(pc1)), float(np.max(pc1))
        tau = (pc1 - pmin) / (pmax - pmin + 1e-12)
        # Orientation alignment (optional)
        if anchor_gene_for_orientation:
            ag = f"{gene_prefix}{anchor_gene_for_orientation}"
            if ag in df.columns:
                corr = np.corrcoef(tau, _as_float_array(df[ag].values))[0, 1]
                if np.isfinite(corr) and corr < 0:
                    tau = 1.0 - tau
    # Assign
    df["tau"] = tau
    return df

# ===============================
# 2) Mediation / convergence assessment with GAM (pyGAM)
# ===============================
import io
import contextlib

def _fit_three_gams_pygam(df_xyzt: pd.DataFrame, lam: float = 1.0, n_splines: int = 8) -> Dict[str, float]:
    """
    M1: Z ~ s(tau) + s(X)
    M2: Z ~ s(tau) + s(Y)
    M3: Z ~ s(tau) + s(X) + s(Y)
    Fit these models using pyGAM.
    If fitting does not converge, return AIC, pX, and pY as NaN.
    """
    XtauX = df_xyzt[["tau", "X"]].values
    XtauY = df_xyzt[["tau", "Y"]].values
    XtauXY = df_xyzt[["tau", "X", "Y"]].values
    Z = df_xyzt["Z"].values
    
    def _safe_fit(X, y, desc):
        try:
            # Fit while suppressing warnings (including pyGAM "did not converge" messages)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with np.errstate(divide='ignore', invalid='ignore'):
                    # Ignore convergence messages printed to stdout/stderr
                    with contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        gam = LinearGAM(
                            s(0, n_splines=n_splines) + s(1, n_splines=n_splines),
                            lam=lam
                        ).fit(X, y)
            aic = float(gam.statistics_.get("AIC", np.nan))
            return gam, aic
        except Exception as e:
            # Only reaches here when the fit truly fails
            print(f"[WARN] GAM fit failed in {desc}: {e}")
            return None, float("nan")
    
    # M1: tau + X
    gam1, aic1 = _safe_fit(XtauX, Z, "M1 (tau+X)")
    
    # M2: tau + Y
    gam2, aic2 = _safe_fit(XtauY, Z, "M2 (tau+Y)")
    
    # M3: tau + X + Y
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(divide='ignore', invalid='ignore'):
                with contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    gam3 = LinearGAM(
                        s(0, n_splines=n_splines) + s(1, n_splines=n_splines) + s(2, n_splines=n_splines),
                        lam=lam
                    ).fit(XtauXY, Z)
        aic3 = float(gam3.statistics_.get("AIC", np.nan))
        pvals3 = np.asarray(gam3.statistics_.get("p_values", [np.nan, np.nan, np.nan])).ravel()
        if len(pvals3) < 3:
            pvals3 = np.pad(pvals3, (0, 3 - len(pvals3)), constant_values=np.nan)
        pX = float(pvals3[1])
        pY = float(pvals3[2])
    except Exception as e:
        print(f"[WARN] GAM fit failed in M3 (tau+X+Y): {e}")
        aic3 = float("nan")
        pX = float("nan")
        pY = float("nan")
    
    return dict(AIC1=aic1, AIC2=aic2, AIC3=aic3, pX=pX, pY=pY)




def analyze_triplet_gam(
    expr_df_with_tau: pd.DataFrame,
    X_gene: str, Y_gene: str, Z_gene: str,
    lam: float = 1.0, n_splines: int = 8,
    B: int = 0, K: int = 40, rng: int = 42,
    p_thresh: float = 0.05, dAIC_thresh: float = 2.0,
    support_thresh: float = 0.6  # Support threshold used for the final decision
) -> Dict[str, Any]:
    """
    Assess mediation X→Y→Z and convergence X→Z←Y using GAM.
    
    - mediated_single / converged_single : decision on the original (single) dataset
    - mediated / converged : final decision based on bootstrap support (when B>0)
    """
    
    df = expr_df_with_tau[["tau", X_gene, Y_gene, Z_gene]].copy()
    df.columns = ["tau", "X", "Y", "Z"]
    df = df.sort_values("tau").reset_index(drop=True)
    
    # --- Fit once on the original dataset ---
    stats = _fit_three_gams_pygam(df, lam=lam, n_splines=n_splines)
    
    A1 = stats.get("AIC1", np.nan)
    A2 = stats.get("AIC2", np.nan)
    A3 = stats.get("AIC3", np.nan)
    pX = stats.get("pX", np.nan)
    pY = stats.get("pY", np.nan)
    
    # Cannot determine
    if not np.isfinite(A3) or (not np.isfinite(pX) and not np.isfinite(pY)):
        return dict(
            X=X_gene, Y=Y_gene, Z=Z_gene,
            pX=pX, pY=pY,
            dAIC_X=np.nan, dAIC_Y=np.nan,
            mediated_single=-1, converged_single=-1,
            mediated=-1, converged=-1,
            med_support=np.nan, con_support=np.nan,
            boot_success_rate=0.0,
            status="undetermined"
        )
    
    dAIC_X = A1 - A3 if np.isfinite(A1) else np.nan
    dAIC_Y = A2 - A3 if np.isfinite(A2) else np.nan
    
    # --- Single-run mediation/convergence (mutually exclusive) ---
    x_sig = (pX < p_thresh)
    y_sig = (pY < p_thresh)
    
    if (not x_sig) and y_sig:
        mediated_single = 1
        converged_single = 0
    elif x_sig and y_sig:
        mediated_single = 0
        converged_single = 1
    else:
        mediated_single = 0
        converged_single = 0
    
    # Construct out here (if B=0, these values are the final result)
    out = dict(
        X=X_gene, Y=Y_gene, Z=Z_gene,
        pX=pX, pY=pY,
        dAIC_X=dAIC_X, dAIC_Y=dAIC_Y,
        mediated_single=mediated_single,
        converged_single=converged_single,
        mediated=mediated_single,
        converged=converged_single,
        med_support=np.nan,
        con_support=np.nan,
        boot_success_rate=0.0,
        status="determined"
    )
    
    # --- Bootstrap from here (skip if B<=0) ---
    if not (B and B > 0):
        return out
    
    n = len(df)
    boots = _block_bootstrap_indices(n, K=K, B=B, rng=rng)
    
    med_hits = 0
    con_hits = 0
    success_count = 0
    
    for idx in boots:
        db = df.iloc[idx].reset_index(drop=True)
        try:
            st = _fit_three_gams_pygam(db, lam=lam, n_splines=n_splines)
            A1b = st.get("AIC1", np.nan)
            A2b = st.get("AIC2", np.nan)
            A3b = st.get("AIC3", np.nan)
            pXb = st.get("pX", np.nan)
            pYb = st.get("pY", np.nan)
            
            if not np.isfinite(A3b) or (not np.isfinite(pXb) and not np.isfinite(pYb)):
                continue
            
            success_count += 1
            
            x_sig_b = (pXb < p_thresh)
            y_sig_b = (pYb < p_thresh)
            
            if (not x_sig_b) and y_sig_b:
                med_b = True
                con_b = False
            elif x_sig_b and y_sig_b:
                med_b = False
                con_b = True
            else:
                med_b = False
                con_b = False
            
            med_hits += int(med_b)
            con_hits += int(con_b)
        
        except Exception as e:
            print(f"[WARN] GAM bootstrap fit failed for ({X_gene},{Y_gene},{Z_gene}): {e}")
            continue
    
    if success_count > 0:
        med_support = med_hits / success_count
        con_support = con_hits / success_count
        boot_success_rate = success_count / float(B)
    else:
        med_support = np.nan
        con_support = np.nan
        boot_success_rate = 0.0
    
    out["med_support"] = med_support
    out["con_support"] = con_support
    out["boot_success_rate"] = boot_success_rate
    
    # --- Determine final labels based on support ---
    # 1) If the fit itself is unstable, keep the single-run result and mark as "unstable"
    if success_count == 0 or boot_success_rate < 0.5:
        out["status"] = "unstable"
        return out
    
    # 2) Choose the side with sufficiently high support (above threshold and larger than the other)
    final_med = 0
    final_con = 0
    
    if (med_support >= support_thresh) and (med_support > con_support):
        final_med = 1
        final_con = 0
    elif (con_support >= support_thresh) and (con_support > med_support):
        final_med = 0
        final_con = 1
    else:
        # Both below threshold or nearly equal → do not force a decision
        final_med = 0
        final_con = 0
    
    out["mediated"] = final_med
    out["converged"] = final_con
    
    # Reflect label meaning in status
    if final_med == 1:
        out["status"] = "mediated_supported"
    elif final_con == 1:
        out["status"] = "converged_supported"
    else:
        out["status"] = "inconclusive"
    
    return out


# ===============================
# 3) Batch apply to consensus_triplets
# ===============================

def run_gam_on_consensus_triplets(
    df_expr: pd.DataFrame,
    df_consensus_triplets: pd.DataFrame,
    gene_prefix: str = "gene_",
    anchor_gene_for_orientation: str = None,
    filter_top: dict = None,
    lam: float = 1.0, n_splines: int = 8,
    B: int = 0, K: int = 40, rng: int = 42,
    p_thresh: float = 0.05, dAIC_thresh: float = 2.0,
    support_thresh: float = 0.6,   # <- Added
    out_csv: str = None,
    work_dir: str = None,      # ★ add: pass WORK_DIR
    img = None,                # ★ add: original image (for multicolor_ihc)
    patch_width: int = None    # ★ add: patch_width (= w) for render_bundle_overlay
) -> pd.DataFrame:
    """
    Run GAM-based mediation/convergence assessment in batch for consensus_triplets.
    
    Parameters:
    - out_csv: must be specified as an absolute path (e.g., "/path/to/output.csv")
    
    Modifications:
    - out_csv accepts only absolute paths
    - Mark undeterminable cases with -1
    - Record bootstrap success rate
    - Mediation and convergence are evaluated in a mutually exclusive manner
    """
    
    print("\n[GAM] ===============================")
    print("[GAM] run_gam_on_consensus_triplets: START")
    print("[GAM] ===============================")
    
    try:
        # ---------------------------------
        # Log input info
        # ---------------------------------
        print(f"[GAM] expr_df shape = {df_expr.shape}")
        print(f"[GAM] consensus_triplets = {len(df_consensus_triplets)}")

        # ---------------------------------
        # Ensure tau
        # ---------------------------------
        print("[GAM] ensuring tau ...")
        expr = ensure_tau_from_df_expr(
            df_expr,
            gene_prefix=gene_prefix,
            anchor_gene_for_orientation=anchor_gene_for_orientation,
            force_recompute=False
        )
        print("[GAM] tau ensured. Columns head:", expr.columns[:10].tolist())
        
        # Strip gene_ prefix
        rename_map = {c: c.replace(gene_prefix, "") for c in expr.columns if c.startswith(gene_prefix)}
        expr_renamed = expr.rename(columns=rename_map)
        
        # ---------------------------------
        # Preprocess triplets
        # ---------------------------------
        if not {"X","Y","Z"}.issubset(df_consensus_triplets.columns):
            print("[GAM][ERROR] df_consensus_triplets does not contain X, Y, Z")
            return pd.DataFrame()
        
        trp = df_consensus_triplets.copy()
        
        # Optional filtering
        if filter_top is not None:
            col = filter_top.get("col", "pi")
            thr = filter_top.get("min", 0.6)
            if col in trp.columns:
                before = len(trp)
                trp = trp.loc[trp[col] >= thr].copy()
                print(f"[GAM] filter: {col}>={thr}: {before}→{len(trp)}")
            else:
                print(f"[GAM][WARN] filter_top column '{col}' not found. Filter is disabled.")
        
        # Available columns
        avail = set(expr_renamed.columns)
        print(f"[GAM] available columns head: {list(list(avail)[:10])}")
        
        # ---------------------------------
        # Run loop
        # ---------------------------------
        print("[GAM] analyzing triplets ...")
        rows = []
        
        for idx, r in trp.iterrows():
            X, Y, Z = str(r["X"]), str(r["Y"]), str(r["Z"])

            # Check if required columns are present
            if not {X, Y, Z}.issubset(avail | {"tau"}):
                print(f"[GAM][SKIP] missing columns for {X}->{Y}->{Z}")
                continue
            
            try:
                result = analyze_triplet_gam(
                    expr_df_with_tau=expr_renamed,
                    X_gene=X, Y_gene=Y, Z_gene=Z,
                    lam=lam, n_splines=n_splines,
                    B=B, K=K, rng=rng,
                    p_thresh=p_thresh, dAIC_thresh=dAIC_thresh,
                    support_thresh=support_thresh   # <- Added
                )
                for k in r.index:
                    if k not in ["X","Y","Z"]:
                        result[k] = r[k]
                rows.append(result)
            
            except Exception as e:
                print(f"[GAM][ERROR] analyze_triplet_gam failed for {X}->{Y}->{Z}: {e}")
                traceback.print_exc()
                continue
        
        # ---------------------------------
        # Convert to DataFrame
        # ---------------------------------
        out = pd.DataFrame(rows)
        print(f"[GAM] total analyzed triplets = {len(out)}")
        
        # Summary statistics
        if len(out) > 0:
            n_undetermined = (out["mediated"] == -1).sum()
            n_mediated = (out["mediated"] == 1).sum()
            n_converged = (out["converged"] == 1).sum()
            print(f"[GAM] Undetermined: {n_undetermined}")
            print(f"[GAM] Mediated: {n_mediated}")
            print(f"[GAM] Converged: {n_converged}")
        
        # ---------------------------------
        # CSV output (absolute path only)
        # ---------------------------------
        if out_csv:
            try:
                # Ensure it is an absolute path
                out_csv_path = os.path.abspath(out_csv)
                print(f"[GAM] Saving CSV to: {out_csv_path}")
                
                # Create directory
                out_dir = os.path.dirname(out_csv_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    print(f"[GAM] Directory ensured: {out_dir}")
                
                # Save CSV
                out.to_csv(out_csv_path, index=False)
                
                # Verify save
                if os.path.exists(out_csv_path):
                    file_size = os.path.getsize(out_csv_path)
                    print(f"[GAM]   CSV successfully saved")
                    print(f"[GAM]   Path: {out_csv_path}")
                    print(f"[GAM]   Size: {file_size:,} bytes")
                else:
                    print(f"[GAM] ✗ CSV save failed - file not found after save")
            except Exception as e:
                print(f"[GAM][ERROR] Failed to save CSV: {e}")
                traceback.print_exc()
        
        # ---------------------------------
        # GAM triplet direction precision summary (separately for mediated / converged)
        # ---------------------------------
        try:
            if (work_dir is not None) and (len(out) > 0):
                rep_dir = Path(work_dir) / "phi_reports"
                rep_dir.mkdir(parents=True, exist_ok=True)
                
                def _ratio_counts_local(df, col):
                    """True ratio and counts for column col (treat as zero if column is missing)"""
                    if (df is None) or (len(df) == 0):
                        return 0.0, 0, 0
                    if col not in df.columns:
                        return 0.0, 0, 0
                    true_count = int(df[col].fillna(False).sum())
                    total_count = int(df[col].notna().sum())
                    ratio = (true_count / total_count) if total_count > 0 else 0.0
                    return ratio, true_count, total_count
                
                df_med = out[out["mediated"] == 1].copy()
                df_con = out[out["converged"] == 1].copy()
                
                summaries = []
                
                # ----- mediated: X→Y / Y→X, Y→Z / Z→Y -----
                if len(df_med) > 0:
                    r_xy, t_xy, n_xy = _ratio_counts_local(df_med, "RegNetwork_XY")
                    r_yx, t_yx, n_yx = _ratio_counts_local(df_med, "RegNetwork_YX")
                    r_yz, t_yz, n_yz = _ratio_counts_local(df_med, "RegNetwork_YZ")
                    r_zy, t_zy, n_zy = _ratio_counts_local(df_med, "RegNetwork_ZY")
                    
                    prec_xy_over_yx_ratio = (r_xy / (r_xy + r_yx)) if (r_xy + r_yx) > 0 else 0.0
                    prec_xy_over_yx_count = (t_xy / (t_xy + t_yx)) if (t_xy + t_yx) > 0 else 0.0
                    
                    prec_yz_over_zy_ratio = (r_yz / (r_yz + r_zy)) if (r_yz + r_zy) > 0 else 0.0
                    prec_yz_over_zy_count = (t_yz / (t_yz + t_zy)) if (t_yz + t_zy) > 0 else 0.0
                    
                    summaries.append({
                        "mode": "mediated",
                        "n_triplets": int(len(df_med)),
                        
                        # For mediated, evaluate XY/YX and YZ/ZY
                        "XY_true_ratio": round(r_xy, 6),
                        "XY_true_count": t_xy,
                        "XY_total": n_xy,
                        "YX_true_ratio": round(r_yx, 6),
                        "YX_true_count": t_yx,
                        "YX_total": n_yx,
                        "precision_XY_over_YX_ratio": round(prec_xy_over_yx_ratio, 6),
                        "precision_XY_over_YX_count": round(prec_xy_over_yx_count, 6),
                        
                        "YZ_true_ratio": round(r_yz, 6),
                        "YZ_true_count": t_yz,
                        "YZ_total": n_yz,
                        "ZY_true_ratio": round(r_zy, 6),
                        "ZY_true_count": t_zy,
                        "ZY_total": n_zy,
                        "precision_YZ_over_ZY_ratio": round(prec_yz_over_zy_ratio, 6),
                        "precision_YZ_over_ZY_count": round(prec_yz_over_zy_count, 6),
                        
                        # For converged, XZ/ZX has no meaning, so leave as None
                        "XZ_true_ratio": None,
                        "XZ_true_count": None,
                        "XZ_total": None,
                        "ZX_true_ratio": None,
                        "ZX_true_count": None,
                        "ZX_total": None,
                        "precision_XZ_over_ZX_ratio": None,
                        "precision_XZ_over_ZX_count": None,
                    })
                
                # ----- converged: X→Z / Z→X, Y→Z / Z→Y -----
                if len(df_con) > 0:
                    # Use XZ/ZX for converged (Note: RegNetwork_XZ/ZX should be added on the scrna side)
                    r_xz, t_xz, n_xz = _ratio_counts_local(df_con, "RegNetwork_XZ")
                    r_zx, t_zx, n_zx = _ratio_counts_local(df_con, "RegNetwork_ZX")
                    r_yz_c, t_yz_c, n_yz_c = _ratio_counts_local(df_con, "RegNetwork_YZ")
                    r_zy_c, t_zy_c, n_zy_c = _ratio_counts_local(df_con, "RegNetwork_ZY")
                    
                    prec_xz_over_zx_ratio = (r_xz / (r_xz + r_zx)) if (r_xz + r_zx) > 0 else 0.0
                    prec_xz_over_zx_count = (t_xz / (t_xz + t_zx)) if (t_xz + t_zx) > 0 else 0.0
                    
                    prec_yz_over_zy_ratio_c = (r_yz_c / (r_yz_c + r_zy_c)) if (r_yz_c + r_zy_c) > 0 else 0.0
                    prec_yz_over_zy_count_c = (t_yz_c / (t_yz_c + t_zy_c)) if (t_yz_c + t_zy_c) > 0 else 0.0
                    
                    summaries.append({
                        "mode": "converged",
                        "n_triplets": int(len(df_con)),
                        
                        # For converged, evaluate XZ/ZX and YZ/ZY
                        "XZ_true_ratio": round(r_xz, 6),
                        "XZ_true_count": t_xz,
                        "XZ_total": n_xz,
                        "ZX_true_ratio": round(r_zx, 6),
                        "ZX_true_count": t_zx,
                        "ZX_total": n_zx,
                        "precision_XZ_over_ZX_ratio": round(prec_xz_over_zx_ratio, 6),
                        "precision_XZ_over_ZX_count": round(prec_xz_over_zx_count, 6),
                        
                        "YZ_true_ratio": round(r_yz_c, 6),
                        "YZ_true_count": t_yz_c,
                        "YZ_total": n_yz_c,
                        "ZY_true_ratio": round(r_zy_c, 6),
                        "ZY_true_count": t_zy_c,
                        "ZY_total": n_zy_c,
                        "precision_YZ_over_ZY_ratio": round(prec_yz_over_zy_ratio_c, 6),
                        "precision_YZ_over_ZY_count": round(prec_yz_over_zy_count_c, 6),
                        
                        # XY/YX for mediated are not meaningful here, so leave them blank
                        "XY_true_ratio": None,
                        "XY_true_count": None,
                        "XY_total": None,
                        "YX_true_ratio": None,
                        "YX_true_count": None,
                        "YX_total": None,
                        "precision_XY_over_YX_ratio": None,
                        "precision_XY_over_YX_count": None,
                    })
                
                if summaries:
                    df_prec_gam = pd.DataFrame(summaries)
                    out_csv_gam = rep_dir / "consensus_triplet_precision_summary_gam.csv"
                    tmp_csv_gam = rep_dir / (out_csv_gam.name + ".tmp")
                    df_prec_gam.to_csv(tmp_csv_gam, index=False)
                    os.replace(tmp_csv_gam, out_csv_gam)
                    print(f"[GAM] Saved GAM-based triplet precision summary: {out_csv_gam}")
                else:
                    print("[GAM] No mediated/converged triplets for precision summary.")
            else:
                print("[GAM] Skipped GAM precision summary (no work_dir or empty result).")
        
        except Exception as e:
            print("[GAM][WARN] Failed to save GAM precision summary:", e)

        
        
        # ---------------------------------
        # Generate overlays for GAM triplets
        # ---------------------------------
        try:
            # Skip if required info is missing
            if (work_dir is None) or (img is None) or (patch_width is None):
                print("[GAM] overlay generation skipped (work_dir/img/patch_width not provided)")
            else:
                
                overlay_dir = Path(work_dir) / "overlays"
                med_dir = overlay_dir / "mediated"
                con_dir = overlay_dir / "converged"
                
                med_dir.mkdir(parents=True, exist_ok=True)
                con_dir.mkdir(parents=True, exist_ok=True)

                print(f"[GAM] Generating overlays into:")
                print(f"[GAM]   mediated  → {med_dir}")
                print(f"[GAM]   converged → {con_dir}")
                
                # Background colors (3-color multicolor), same as existing
                color_seq = [
                    (0.05, 0.10, 0.95),  # Red (BGR)
                    (0.10, 0.95, 0.10),  # Green
                    (0.95, 0.10, 0.05),  # Blue
                ]
                
                # expr: tau + x,y + gene_*
                #
                # Already handled at the beginning; no need to recompute
                #expr = ensure_tau_from_df_expr(
                #    df_expr,
                #    gene_prefix=gene_prefix,
                #    anchor_gene_for_orientation=anchor_gene_for_orientation,
                #    force_recompute=False
                #)
                
                n_generated_med = 0
                n_generated_con = 0
                
                for _, r in out.iterrows():
                    X = str(r["X"])
                    Y = str(r["Y"])
                    Z = str(r["Z"])
                    
                    mediated  = int(r.get("mediated", 0))
                    converged = int(r.get("converged", 0))
                    
                    # Do not generate overlays when both are 0
                    if mediated == 0 and converged == 0:
                        continue
                    
                    # Check that required gene_ columns are available
                    colX = f"{gene_prefix}{X}"
                    colY = f"{gene_prefix}{Y}"
                    colZ = f"{gene_prefix}{Z}"
                    required_cols = [colX, colY, colZ, "x", "y"]
                    
                    if not all(c in expr.columns for c in required_cols):
                        print(f"[GAM][WARN] Missing columns for {X}->{Y}->{Z}, skip overlay.")
                        continue
                    
                    df_trip_overlay = pd.DataFrame({
                        "x": expr["x"].to_numpy(),
                        "y": expr["y"].to_numpy(),
                        "gene_X": expr[colX].to_numpy(),
                        "gene_Y": expr[colY].to_numpy(),
                        "gene_Z": expr[colZ].to_numpy(),
                    })
                    
                    # Qhull protection (render may fail if there are too few points)
                    xy = df_trip_overlay[["x", "y"]].to_numpy()
                    mask_finite = np.isfinite(xy).all(axis=1)
                    xy = xy[mask_finite]
                    if xy.shape[0] < 4:
                        print(f"[GAM][INFO] Too few valid points for {X}->{Y}->{Z}, skip overlay.")
                        continue
                    xy_unique = np.unique(xy, axis=0)
                    if xy_unique.shape[0] < 4:
                        print(f"[GAM][INFO] Too few unique points for {X}->{Y}->{Z}, skip overlay.")
                        continue
                    
                    # Output path and mode info
                    if mediated == 1 and converged == 0:
                        out_png = med_dir / f"{X}_{Y}_{Z}.png"
                        bundle_mode = "mediated"
                    elif converged == 1 and mediated == 0:
                        out_png = con_dir / f"{X}_{Y}_{Z}.png"
                        bundle_mode = "converged"
                    else:
                        # Just in case: do not generate when both are 1
                        continue
                    
                    dir_XY = r.get("dir_XY_consensus", r.get("dir_XY", "neutral"))
                    dir_YZ = r.get("dir_YZ_consensus", r.get("dir_YZ", "neutral"))
                    phi_XY = r.get("phi_XY_mean", None)
                    phi_YZ = r.get("phi_YZ_mean", None)
                    
                    params = {
                        "bundle_mode": bundle_mode,
                        "stream_enable": True,
                        "relations": {
                            "dir_XY": dir_XY,
                            "dir_YZ": dir_YZ,
                            "phi_XY_signed": phi_XY,
                            "phi_YZ_signed": phi_YZ,
                        },
                    }
                    
                    try:
                        # Background multicolor IHC (reuse existing function)
                        trip_img = multicolor_ihc(
                            img,
                            expr,
                            work_dir,
                            gene_list=[X, Y, Z],
                            color_sequence=color_seq,
                            return_image=True
                        )
                        
                        ok = render_bundle_overlay(
                            trip_img,
                            df_trip_overlay,
                            ("gene_X", "gene_Y", "gene_Z"),
                            str(out_png),
                            params=params,
                            use_field_columns=False,
                            patch_width=patch_width
                        )
                        
                        if ok:
                            if mediated == 1 and converged == 0:
                                n_generated_med += 1
                            elif converged == 1 and mediated == 0:
                                n_generated_con += 1
                    
                    except Exception as e:
                        print(f"[GAM][WARN] Overlay generation failed for {X}->{Y}->{Z}: {e}")
                        continue

                print(f"[GAM] Overlay generation summary:")
                print(f"[GAM]   mediated  overlays: {n_generated_med}")
                print(f"[GAM]   converged overlays: {n_generated_con}")
                
                
                # ---------------------------------
                # Generate overlays for NULL triplets (use the same df_expr/expr as real)
                # ---------------------------------
                # For each mode, sample null triplets to match the number of real triplets
                
                # Aggregate real triplets by mode
                real_med_triplets = []
                real_con_triplets = []
                for _, r in out.iterrows():
                    X = str(r["X"])
                    Y = str(r["Y"])
                    Z = str(r["Z"])
                    mediated_flag  = int(r.get("mediated", 0)) == 1
                    converged_flag = int(r.get("converged", 0)) == 1
                    
                    if mediated_flag and not converged_flag:
                        real_med_triplets.append((X, Y, Z))
                    elif converged_flag and not mediated_flag:
                        real_con_triplets.append((X, Y, Z))
                    # Cases with both 0 or both 1 are not used as null comparison targets
                
                n_real_med = len(real_med_triplets)
                n_real_con = len(real_con_triplets)
                
                if n_real_med == 0 and n_real_con == 0:
                    print("[GAM-NULL] No mediated/converged triplets; skip NULL generation.")
                else:
                    print(f"[GAM-NULL] #real mediated  triplets = {n_real_med}")
                    print(f"[GAM-NULL] #real converged triplets = {n_real_con}")
                    
                    overlay_null_dir = Path(work_dir) / "overlays_null"
                    null_med_dir = overlay_null_dir / "mediated"
                    null_con_dir = overlay_null_dir / "converged"
                    
                    null_med_dir.mkdir(parents=True, exist_ok=True)
                    null_con_dir.mkdir(parents=True, exist_ok=True)
                    
                    print(f"[GAM-NULL] Generating NULL overlays into:")
                    print(f"[GAM-NULL]   mediated  → {null_med_dir}")
                    print(f"[GAM-NULL]   converged → {null_con_dir}")
                    
                    # gene_pool: extract from columns in expr with the given gene_prefix
                    if gene_prefix is not None and len(gene_prefix) > 0:
                        raw_genes = [
                            col[len(gene_prefix):]
                            for col in expr.columns
                            if col.startswith(gene_prefix)
                        ]
                    else:
                        # In practice, the no-prefix case is rare, but keep a fallback
                        bad_cols = {"x", "y", "tau"}
                        raw_genes = [
                            col for col in expr.columns
                            if col not in bad_cols
                        ]
                    
                    # Exclude genes with extremely low expression or variance
                    # (avoid genes whose paths cannot be meaningfully drawn)
                    min_nonzero_frac = 0.02
                    min_var = 1e-5
                    gene_pool = []
                    for g in raw_genes:
                        col = f"{gene_prefix}{g}" if gene_prefix and not g.startswith(gene_prefix) else g
                        if col not in expr.columns:
                            continue
                        v = pd.to_numeric(expr[col], errors="coerce").to_numpy()
                        if np.mean(v > 0) < min_nonzero_frac:
                            continue
                        if np.var(v) < min_var:
                            continue
                        if gene_prefix is not None and len(gene_prefix) > 0 and col.startswith(gene_prefix):
                            gene_name = col[len(gene_prefix):]
                        else:
                            gene_name = col
                        gene_pool.append(gene_name)
                    
                    gene_pool = sorted(set(gene_pool))
                    
                    if len(gene_pool) < 3:
                        print("[GAM-NULL][WARN] gene_pool too small; skip NULL generation.")
                    else:
                        # Collect all real triplets as the forbidden set for null sampling
                        real_all_set = set(real_med_triplets) | set(real_con_triplets)

                        def _sample_null_triplets(n_target, rng, gene_pool, forbid_set):
                            """
                            Randomly sample up to n_target triplets from gene_pool,
                            avoiding duplicates and any triplets in forbid_set.
                            """
                            null_triplets = []
                            guard = 0
                            while len(null_triplets) < n_target and guard < 10000:
                                guard += 1
                                a, b, c = rng.choice(gene_pool, size=3, replace=False)
                                t = (str(a), str(b), str(c))
                                if t in forbid_set:
                                    continue
                                if t in null_triplets:
                                    continue
                                null_triplets.append(t)
                            return null_triplets
                        
                        rng_null = np.random.default_rng(123)
                        
                        # For each mode, sample null triplets to match the number of real ones
                        null_triplets_med = _sample_null_triplets(
                            n_real_med, rng_null, gene_pool, real_all_set
                        )
                        null_triplets_con = _sample_null_triplets(
                            n_real_con, rng_null, gene_pool, real_all_set
                        )
                        
                        print(f"[GAM-NULL] Requested {n_real_med} null (mediated), sampled {len(null_triplets_med)}")
                        print(f"[GAM-NULL] Requested {n_real_con} null (converged), sampled {len(null_triplets_con)}")
                        
                        n_null_med_total = 0   # Number of trials (mediated mode)
                        n_null_med_ok    = 0   # With valid paths
                        n_null_con_total = 0   # Number of trials (converged mode)
                        n_null_con_ok    = 0   # With valid paths
                        
                        # ---- NULL for mediated mode ----
                        for (Xr, Yr, Zr) in null_triplets_med:
                            colX = f"{gene_prefix}{Xr}"
                            colY = f"{gene_prefix}{Yr}"
                            colZ = f"{gene_prefix}{Zr}"
                            
                            required_cols = [colX, colY, colZ, "x", "y"]
                            if not all(c in expr.columns for c in required_cols):
                                continue
                            
                            df_trip_null = pd.DataFrame({
                                "x": expr["x"].to_numpy(),
                                "y": expr["y"].to_numpy(),
                                "gene_X": expr[colX].to_numpy(),
                                "gene_Y": expr[colY].to_numpy(),
                                "gene_Z": expr[colZ].to_numpy(),
                            })
                            
                            # Qhull protection
                            xy = df_trip_null[["x", "y"]].to_numpy()
                            mask_finite = np.isfinite(xy).all(axis=1)
                            xy = xy[mask_finite]
                            if xy.shape[0] < 4:
                                continue
                            xy_unique = np.unique(xy, axis=0)
                            if xy_unique.shape[0] < 4:
                                continue
                            
                            try:
                                trip_img = multicolor_ihc(
                                    img,
                                    expr,
                                    work_dir,
                                    gene_list=[Xr, Yr, Zr],
                                    color_sequence=color_seq,
                                    return_image=True
                                )
                            except Exception as e:
                                print(f"[GAM-NULL][WARN] multicolor_ihc failed for NULL (mediated) {Xr},{Yr},{Zr}: {e}")
                                continue
                            
                            out_png_med = null_med_dir / f"{Xr}_{Yr}_{Zr}.png"
                            params_med = {
                                "bundle_mode": "mediated",
                                "stream_enable": True,
                                "relations": {
                                    "dir_XY": "neutral",
                                    "dir_YZ": "neutral",
                                    "phi_XY_signed": None,
                                    "phi_YZ_signed": None,
                                },
                            }
                            n_null_med_total += 1
                            ok_med = False
                            try:
                                ok_med = render_bundle_overlay(
                                    trip_img,
                                    df_trip_null,
                                    ("gene_X", "gene_Y", "gene_Z"),
                                    str(out_png_med),
                                    params=params_med,
                                    use_field_columns=False,
                                    patch_width=patch_width
                                )
                            except Exception as e:
                                print(f"[GAM-NULL][WARN] mediated overlay failed for NULL {Xr},{Yr},{Zr}: {e}")
                                ok_med = False
                            
                            if ok_med:
                                n_null_med_ok += 1
                        
                        # ---- NULL for converged mode ----
                        for (Xr, Yr, Zr) in null_triplets_con:
                            colX = f"{gene_prefix}{Xr}"
                            colY = f"{gene_prefix}{Yr}"
                            colZ = f"{gene_prefix}{Zr}"
                            
                            required_cols = [colX, colY, colZ, "x", "y"]
                            if not all(c in expr.columns for c in required_cols):
                                continue
                            
                            df_trip_null = pd.DataFrame({
                                "x": expr["x"].to_numpy(),
                                "y": expr["y"].to_numpy(),
                                "gene_X": expr[colX].to_numpy(),
                                "gene_Y": expr[colY].to_numpy(),
                                "gene_Z": expr[colZ].to_numpy(),
                            })
                            
                            # Qhull protection
                            xy = df_trip_null[["x", "y"]].to_numpy()
                            mask_finite = np.isfinite(xy).all(axis=1)
                            xy = xy[mask_finite]
                            if xy.shape[0] < 4:
                                continue
                            xy_unique = np.unique(xy, axis=0)
                            if xy_unique.shape[0] < 4:
                                continue
                            
                            try:
                                trip_img = multicolor_ihc(
                                    img,
                                    expr,
                                    work_dir,
                                    gene_list=[Xr, Yr, Zr],
                                    color_sequence=color_seq,
                                    return_image=True
                                )
                            except Exception as e:
                                print(f"[GAM-NULL][WARN] multicolor_ihc failed for NULL (converged) {Xr},{Yr},{Zr}: {e}")
                                continue
                            
                            out_png_con = null_con_dir / f"{Xr}_{Yr}_{Zr}.png"
                            params_con = {
                                "bundle_mode": "converged",
                                "stream_enable": True,
                                "relations": {
                                    "dir_XY": "neutral",
                                    "dir_YZ": "neutral",
                                    "phi_XY_signed": None,
                                    "phi_YZ_signed": None,
                                },
                            }
                            n_null_con_total += 1
                            ok_con = False
                            try:
                                ok_con = render_bundle_overlay(
                                    trip_img,
                                    df_trip_null,
                                    ("gene_X", "gene_Y", "gene_Z"),
                                    str(out_png_con),
                                    params=params_con,
                                    use_field_columns=False,
                                    patch_width=patch_width
                                )
                            except Exception as e:
                                print(f"[GAM-NULL][WARN] converged overlay failed for NULL {Xr},{Yr},{Zr}: {e}")
                                ok_con = False
                            
                            if ok_con:
                                n_null_con_ok += 1
                        
                        print("[GAM-NULL] Overlay generation summary (NULL triplets):")
                        if n_null_med_total > 0:
                            success_rate_med = n_null_med_ok / n_null_med_total
                            print(f"[GAM-NULL]   mediated  : {n_null_med_ok} / {n_null_med_total} "
                                  f"({success_rate_med:.1%})")
                        if n_null_con_total > 0:
                            success_rate_con = n_null_con_ok / n_null_con_total
                            print(f"[GAM-NULL]   converged : {n_null_con_ok} / {n_null_con_total} "
                                  f"({success_rate_con:.1%})")
                        
                        # Rough comparison with the number of real overlays
                        if n_generated_med > 0 or n_generated_con > 0:
                            print(f"[GAM] Comparison (Real vs NULL):")
                            if n_generated_med > 0 and n_null_med_total > 0:
                                print(f"[GAM]   mediated  : Real={n_generated_med}, NULL={n_null_med_ok}/{n_null_med_total}")
                            if n_generated_con > 0 and n_null_con_total > 0:
                                print(f"[GAM]   converged : Real={n_generated_con}, NULL={n_null_con_ok}/{n_null_con_total}")
                        
                        
                        # ---------------------------------
                        # Write statistical information to files
                        # ---------------------------------
                        try:
                            #stats_csv_path = overlay_dir / "overlay_statistics.csv"
                            #stats_txt_path = overlay_dir / "overlay_statistics.txt"
                            stats_csv_path = os.path.join(work_dir, "phi_reports", "overlay_statistics.csv")
                            stats_txt_path = os.path.join(work_dir, "phi_reports", "overlay_statistics.txt")
                            
                            # Number of real triplet attempts (total GAM-determined mediated/converged)
                            n_real_med_attempted = (out["mediated"] == 1).sum()
                            n_real_con_attempted = (out["converged"] == 1).sum()
                            
                            # Prepare CSV-style output
                            stats_data = []
                            
                            # Row for mediated
                            if n_null_med_total > 0:
                                null_med_success_rate = n_null_med_ok / n_null_med_total
                            else:
                                null_med_success_rate = 0.0
                            
                            if n_real_med_attempted > 0:
                                real_med_success_rate = n_generated_med / n_real_med_attempted
                            else:
                                real_med_success_rate = 0.0
                            
                            stats_data.append({
                                "mode": "mediated",
                                "real_attempted": n_real_med_attempted,
                                "real_success": n_generated_med,
                                "real_success_rate": real_med_success_rate,
                                "null_attempted": n_null_med_total,
                                "null_success": n_null_med_ok,
                                "null_success_rate": null_med_success_rate
                            })
                            
                            # converged行
                            if n_null_con_total > 0:
                                null_con_success_rate = n_null_con_ok / n_null_con_total
                            else:
                                null_con_success_rate = 0.0
                            
                            if n_real_con_attempted > 0:
                                real_con_success_rate = n_generated_con / n_real_con_attempted
                            else:
                                real_con_success_rate = 0.0
                            
                            stats_data.append({
                                "mode": "converged",
                                "real_attempted": n_real_con_attempted,
                                "real_success": n_generated_con,
                                "real_success_rate": real_con_success_rate,
                                "null_attempted": n_null_con_total,
                                "null_success": n_null_con_ok,
                                "null_success_rate": null_con_success_rate
                            })
                            
                            # Convert to DataFrame and output as CSV
                            df_stats = pd.DataFrame(stats_data)
                            df_stats.to_csv(stats_csv_path, index=False)
                            print(f"[GAM] Statistics saved to CSV: {stats_csv_path}")
                            
                            # Also output in text format (human-readable)
                            with open(stats_txt_path, 'w') as f:
                                f.write("=" * 60 + "\n")
                                f.write("Overlay Generation Statistics\n")
                                f.write("=" * 60 + "\n\n")
                                
                                f.write("Real Triplets (consensus):\n")
                                if n_real_med_attempted > 0:
                                    f.write(f"  mediated  : {n_generated_med} / {n_real_med_attempted} ({real_med_success_rate:.1%})\n")
                                else:
                                    f.write(f"  mediated  : N/A\n")
                                
                                if n_real_con_attempted > 0:
                                    f.write(f"  converged : {n_generated_con} / {n_real_con_attempted} ({real_con_success_rate:.1%})\n")
                                else:
                                    f.write(f"  converged : N/A\n")
                                
                                f.write("\nNULL Triplets (random):\n")
                                if n_null_med_total > 0:
                                    f.write(f"  mediated  : {n_null_med_ok} / {n_null_med_total} ({null_med_success_rate:.1%})\n")
                                else:
                                    f.write(f"  mediated  : N/A\n")
                                
                                if n_null_con_total > 0:
                                    f.write(f"  converged : {n_null_con_ok} / {n_null_con_total} ({null_con_success_rate:.1%})\n")
                                else:
                                    f.write(f"  converged : N/A\n")
                                
                                f.write("\n" + "=" * 60 + "\n")
                                f.write("Comparison:\n")
                                f.write("=" * 60 + "\n\n")
                                
                                if n_real_med_attempted > 0 and n_null_med_total > 0:
                                    f.write(f"mediated:\n")
                                    f.write(f"  Real: {n_generated_med} / {n_real_med_attempted} ({real_med_success_rate:.1%})\n")
                                    f.write(f"  NULL: {n_null_med_ok} / {n_null_med_total} ({null_med_success_rate:.1%})\n")
                                    if null_med_success_rate > 0:
                                        enrichment = real_med_success_rate / null_med_success_rate
                                        f.write(f"  Enrichment: {enrichment:.2f}x\n")
                                    f.write("\n")
                                
                                if n_real_con_attempted > 0 and n_null_con_total > 0:
                                    f.write(f"converged:\n")
                                    f.write(f"  Real: {n_generated_con} / {n_real_con_attempted} ({real_con_success_rate:.1%})\n")
                                    f.write(f"  NULL: {n_null_con_ok} / {n_null_con_total} ({null_con_success_rate:.1%})\n")
                                    if null_con_success_rate > 0:
                                        enrichment = real_con_success_rate / null_con_success_rate
                                        f.write(f"  Enrichment: {enrichment:.2f}x\n")
                                    f.write("\n")
                            
                            print(f"[GAM] Statistics saved to TXT: {stats_txt_path}")
                        
                        except Exception as e:
                            print(f"[GAM][WARN] Failed to save statistics files: {e}")
        
        except Exception as e:
            print("[GAM][WARN] Overlay generation block failed:", e)
        
        
        print("[GAM] run_gam_on_consensus_triplets: END")
        print("[GAM] ===============================\n")
        
        return out
    
    except Exception as e:
        print("[GAM][FATAL] Unexpected exception in run_gam_on_consensus_triplets:", e)
        traceback.print_exc()
        return pd.DataFrame()



