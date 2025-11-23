"""
Overlay / field / visualization utilities for SpeF-Phixer.

- φ-mixing 計算
- 離散化
- ランダム経路生成 (for path bundling)
- virtual multicolor IHC
- KDE-based path bundling
- bundle overlay rendering

All functions use 4-space indentation.
"""

from __future__ import annotations

import os
import math
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata

import cv2
from PIL import Image


# =========================================================
# 基本ユーティリティ
# =========================================================

def _rng(seed: int):
    """
    NumPy random generator wrapper.
    """
    return np.random.default_rng(seed)


def _softmax_temperature(p: np.ndarray, tau: float = 1.0, eps: float = 1e-12) -> np.ndarray:
    """
    温度付き softmax.
    """
    p = np.asarray(p, dtype=float)
    p = p / (np.sum(p) + eps)
    if tau != 1.0:
        z = np.exp(np.log(p + eps) / tau)
        p = z / (np.sum(z) + eps)
    return p


def _sample_one_label(
    prob_row_dict: Dict[str, float],
    flag_list: List[str],
    top_m: Optional[int] = None,
    tau: float = 1.0,
    epsilon: float = 0.0,
    rng=None
) -> Tuple[Optional[str], float]:
    """
    1 細胞に対し、prob_<LABEL> から 1 ラベルをサンプリングする。
    top-m → 温度 softmax → ε-greedy。
    """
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

    # top-m 選択
    if top_m is not None and top_m < len(p):
        idx = np.argsort(p)[::-1][:top_m]
        labels = [labels[i] for i in idx]
        p = p[idx]

    # 温度 softmax
    p = _softmax_temperature(p, tau=max(tau, 1e-6))

    # ε-greedy
    if epsilon > 0.0 and (rng.random() < epsilon):
        choice = rng.integers(0, len(labels))
    else:
        choice = rng.choice(len(labels), p=p / (np.sum(p) + 1e-12))

    return labels[choice], float(p[choice])


def _load_profiles(MODEL_DIR: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    ai_label_profiles/mean_expression_profiles.csv,
    ai_label_profiles/std_expression_profiles.csv を読み込む。
    """
    base = Path(MODEL_DIR) / "ai_label_profiles"
    mean_df = pd.read_csv(base / "mean_expression_profiles.csv", index_col=0)
    std_df = pd.read_csv(base / "std_expression_profiles.csv", index_col=0)

    assert (mean_df.index == std_df.index).all()
    assert (mean_df.columns == std_df.columns).all()

    return mean_df, std_df


def _synthesize_expression_for_label(
    label: str,
    genes: List[str],
    mean_df: pd.DataFrame,
    std_df: pd.DataFrame,
    rng
) -> np.ndarray:
    """
    1 細胞の合成 scRNA 発現ベクトルを生成する。
    遺伝子ごとに N(mean, std^2)、負値は 0 にクリップ。
    """
    if label not in mean_df.index:
        return np.zeros(len(genes), dtype=float)

    m = mean_df.loc[label, genes].to_numpy(dtype=float, copy=True)
    s = std_df.loc[label, genes].to_numpy(dtype=float, copy=True)
    s = np.maximum(s, 1e-8)

    x = rng.normal(m, s)
    return np.clip(x, 0.0, None)
# =========================================================
# φ-mixing / 離散化ユーティリティ
# =========================================================

def _compute_inverse_square_field(
    xy: np.ndarray,
    values: np.ndarray,
    k: int = 50,
    radius: Optional[float] = None,
    eps: float = 1e-6
) -> np.ndarray:
    """
    values[j] / dist(i,j)^2 を近傍点に対して集計した簡易ポテンシャル場。
    """
    tree = cKDTree(xy)
    n = xy.shape[0]
    field = np.zeros(n, dtype=float)

    if radius is not None:
        # 半径ベース近傍
        for i in range(n):
            idxs = tree.query_ball_point(xy[i], r=radius)
            if i in idxs:
                idxs.remove(i)
            if len(idxs) == 0:
                continue
            d2 = np.sum((xy[idxs] - xy[i]) ** 2, axis=1) + eps
            field[i] = np.sum(values[idxs] / d2)
    else:
        # k近傍版
        d, idx = tree.query(xy, k=min(k + 1, n), workers=-1)
        for i in range(n):
            neis = idx[i]
            dis2 = d[i] ** 2 + eps
            mask = neis != i
            neis = neis[mask]
            dis2 = dis2[mask]
            if len(neis) > 0:
                field[i] = np.sum(values[neis] / dis2)

    return field


def _equal_width_discretize_common(
    arrays: List[np.ndarray],
    Q: int = 10,
    qmin: float = 0.01,
    qmax: float = 0.99,
    jitter: float = 1e-9,
    rng=None
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    複数配列を同一レンジで離散化。
    percentile(qmin,qmax) でレンジを決めて等幅ビン。
    """
    allv = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    lo = np.quantile(allv, qmin)
    hi = np.quantile(allv, qmax)

    if hi <= lo:
        lo = float(np.min(allv))
        hi = float(np.max(allv) + 1e-9)

    bins = np.linspace(lo, hi, Q + 1)
    out = []

    for a in arrays:
        x = np.asarray(a, dtype=float)
        if rng is not None and jitter > 0:
            x = x + rng.normal(0, jitter, size=x.shape)
        out.append(np.digitize(x, bins[1:-1], right=False).astype(int))

    return out, bins


def _phi_mixing_discrete(Xj: np.ndarray, Xi: np.ndarray) -> float:
    """
    φ(Xj | Xi) の離散版。

    φ = max_b 0.5 * sum_a |P(Xj=a | Xi=b) - P(Xj=a)|
    """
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
        phi = max(phi, float(diff))

    return phi


def _phi_matrix_triplet(Aq, Bq, Cq) -> pd.DataFrame:
    """
    3 つの離散列 (Aq,Bq,Cq) から φ-mix 行列を作成。
    index = [gene_A, gene_B, gene_C]
    columns = 同じ
    """
    genes = ["gene_A", "gene_B", "gene_C"]
    Qm = pd.DataFrame(0.0, index=genes, columns=genes)
    disc = {
        "gene_A": Aq,
        "gene_B": Bq,
        "gene_C": Cq
    }

    for i, j in itertools.permutations(range(3), 2):
        src = genes[i]
        dst = genes[j]
        Qm.loc[dst, src] = _phi_mixing_discrete(disc[dst], disc[src])

    return Qm


def _best_chain_score(
    phi_df: pd.DataFrame,
    w_asym: float = 0.7
) -> Optional[Tuple[float, Tuple[str, str, str]]]:
    """
    Find the optimal ordering (X, Y, Z) from a triplet (A, B, C) by evaluating
    all permutations and selecting the one with the best balance of link strength
    (φ) and directionality (asymmetry).

    Score computation:
        score = min(score_XY, score_YZ)
        where score_XY = φ(Y|X) + w_asym * (φ(Y|X) - φ(X|Y))
              score_YZ = φ(Z|Y) + w_asym * (φ(Z|Y) - φ(Y|Z))

    Parameters
    ----------
    phi_df : pd.DataFrame
        φ-mixing matrix with index/columns: ['gene_A', 'gene_B', 'gene_C'].
        phi_df.loc[j, i] represents φ(j|i), the influence of i on j.
    w_asym : float, default=0.7
        Weight for asymmetry term. Recommended range: 0.0-1.0
        - 0.0: φ-strength only (ignores directionality)
        - 0.5: balanced mode
        - 1.0: equal weight for φ and asymmetry

    Returns
    -------
    tuple or None
        (score, (x, y, z)) where:
        - score: minimum link score
        - (x, y, z): optimal gene ordering (placeholder names)
        Returns None if phi_df is empty.
    """
    genes = list(phi_df.index)
    if len(genes) != 3:
        return None

    best = None

    for perm in itertools.permutations(genes, 3):
        x, y, z = perm

        phi_yx = float(phi_df.loc[y, x])
        phi_xy = float(phi_df.loc[x, y])
        phi_zy = float(phi_df.loc[z, y])
        phi_yz = float(phi_df.loc[y, z])

        asym_xy = phi_yx - phi_xy
        asym_yz = phi_zy - phi_yz

        score_xy = phi_yx + w_asym * asym_xy
        score_yz = phi_zy + w_asym * asym_yz
        score = min(score_xy, score_yz)

        if (best is None) or (score > best[0]):
            best = (score, (x, y, z))

    return best


def _edges_from_phi(
    phi_df: pd.DataFrame,
    strategy: str = "percentile",
    tau: float = 0.02,
    perc: float = 95,
    topk_per_source: Optional[int] = None
) -> List[Tuple[str, str, float]]:
    """
    φ-mix 行列からエッジを抽出。
    """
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


def _prune_phixer(edges: List[Tuple[str, str, float]], phi_df: pd.DataFrame):
    """
    Phixer の prune 条件を単純化して実装。
    """
    keep = set((u, v) for u, v, _ in edges)
    W = {(u, v): float(phi_df.loc[v, u]) for u, v, _ in edges}
    nodes = list(phi_df.index)

    for i in nodes:
        for j in nodes:
            if j == i:
                continue
            for k in nodes:
                if k == i or k == j:
                    continue
                if (i, k) in keep and (i, j) in keep and (j, k) in keep:
                    if W[(i, k)] <= min(W[(i, j)], W[(j, k)]):
                        keep.discard((i, k))

    return [(u, v, W[(u, v)]) for (u, v) in keep]


# =========================================================
# Default Parameters for KDE Edge Bundling
# =========================================================

DEFAULT_PARAMS = {
    # Path generation
    "knn_k": 20,
    "sigma_dist": 120.0,
    "seed_q": 0.58,
    "low_q": 0.58,
    "target_q": 0.70,
    "switch_q": 0.82,
    "max_paths": 1200,
    "max_steps": 240,

    # Top-m selection & downhill tolerance
    "top_m": 5,
    "tau_pow": 0.6,
    "epsilon_down": 0.00,
    "nonincreasing_budget": 8,
    "repeats_per_seed": 8,

    # Converged mode specific
    "seed_q_converged": 0.52,
    "low_q_converged": 0.60,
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

    # Path rendering
    "lw_base": 1.6,
    "color_XY": (0.95, 0.25, 0.25, 0.25),
    "color_YZ": (0.15, 0.5, 0.95, 0.40),
    "alpha": 0.7,
    "width_by_density": True,
    "density_sigma_render": 3.0,

    # Expression rendering
    "show_expression": True,
    "color_X": (0.05, 0.10, 0.95),
    "color_Y": (0.10, 0.95, 0.10),
    "color_Z": (0.95, 0.10, 0.05),
    "expression_alpha": 0.85,
    "expression_normalize_factor": 1.0,
    "expression_contrast_power": 0.8,
    "expression_threshold": 0.05,
    "expression_grid_res": 4.0,
    "expression_sigma": 25.0,
    "expression_use_interpolation": False,
    "expression_raster_radius": 4.0,
    "expression_display_threshold": 0.02,
}


# =========================================================
# Virtual Multicolor IHC
# =========================================================

def multicolor_ihc(
    img: Image.Image,
    df_aug: pd.DataFrame,
    gene_list: Optional[List[str]] = None,
    w: int = 64,
    v: int = 32,
    out_path: Optional[str] = None,
    color_sequence: Optional[List[Tuple[float, float, float]]] = None,
    return_image: bool = False,
):
    """
    各遺伝子の「パッチベース潜在場 → 全画素展開 → 平滑化」
    をカラー合成した Virtual multicolor IHC。

    Parameters
    ----------
    img : PIL.Image
        原画像 (RGB)
    df_aug : DataFrame
        x, y, gene_<g> を含む DataFrame（推定発現付き）
    gene_list : list[str]
        可視化する遺伝子名（デフォルト6遺伝子）
    w : int
        パッチサイズ
    v : int
        ストライド
    out_path : str
        保存先
    color_sequence : list[(r,g,b)]
        各遺伝子に対応する 0..1 RGB のタプル
    return_image : bool
        True → PIL.Image を返す

    Returns
    -------
    None or PIL.Image
    """
    if gene_list is None:
        gene_list = ["EPCAM", "CDX2", "CD8A", "MS4A1", "ITGAE", "CD68"]

    if out_path is None:
        out_path = "virtual_multicolor_ihc.png"

    # PIL → OpenCV BGR
    bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]

    # ---------------------------------------------------------
    # 1. Nucleus mask generation (OpenCV)
    # ---------------------------------------------------------
    paramD = 41.0   # Gaussian kernel (odd)
    paramE = 0.0    # background sub
    paramF = 0.0    # edge threshold

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    k = int(paramD)
    if k % 2 == 0:
        k = max(3, k + 1)

    if paramE > 0:
        blur = cv2.GaussianBlur(gray, (k, k), 0)
        bg_removed = cv2.subtract(gray, (paramE * blur).astype(np.uint8))
    else:
        bg_removed = gray.copy()

    # Otsu threshold (nuclei = black → invert)
    _, nuc_mask = cv2.threshold(
        bg_removed, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    # optional edge
    if paramF >= 10:
        t1 = int(paramF)
        t2 = int(max(paramF * 2.5, t1 + 1))
        edges = cv2.Canny(bg_removed, t1, t2)
        nuc_mask = cv2.bitwise_or(nuc_mask, edges)

    # Base image (nuclei=white)
    base_gray = gray.copy()
    base_gray[nuc_mask > 0] = 255
    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    # ---------------------------------------------------------
    # 2. パッチ格子
    # ---------------------------------------------------------
    offset_x = int(w / 2 - v / 2)
    offset_y = int(w / 2 - v / 2)

    nx = int(np.floor((W - w) / v)) + 1
    ny = int(np.floor((H - w) / v)) + 1

    nx = max(nx, 1)
    ny = max(ny, 1)

    xs = pd.to_numeric(df_aug["x"], errors="coerce").to_numpy()
    ys = pd.to_numeric(df_aug["y"], errors="coerce").to_numpy()
    valid = np.isfinite(xs) & np.isfinite(ys)

    xs = xs[valid].astype(int)
    ys = ys[valid].astype(int)

    # 座標→パッチ index
    def _grid_index(x, y):
        cx = x + w // 2
        cy = y + w // 2
        j = (cx - offset_x) // v
        i = (cy - offset_y) // v
        return int(i), int(j)

    # robust 0-1
    def _robust01(A):
        A = A.astype(np.float32)
        p1, p99 = np.percentile(A, [1, 99])
        if p99 <= p1:
            p1, p99 = float(np.min(A)), float(np.max(A) + 1e-12)
        return np.clip((A - p1) / (p99 - p1 + 1e-12), 0.0, 1.0)

    # ---------------------------------------------------------
    # 3. 遺伝子カラー設定
    # ---------------------------------------------------------
    color_table_default = {
        "EPCAM": (0.05, 0.85, 0.95),
        "CDX2": (0.80, 0.55, 0.95),
        "CD8A": (0.05, 0.10, 0.95),
        "MS4A1": (0.95, 0.75, 0.20),
        "ITGAE": (0.20, 0.95, 0.25),
        "CD68": (0.70, 0.90, 0.30),
    }

    if color_sequence is not None:
        color_map = {}
        for idx, gene in enumerate(gene_list):
            if idx < len(color_sequence):
                color_map[gene] = color_sequence[idx]
            else:
                color_map[gene] = (0.6, 0.7, 0.95)
    else:
        color_map = color_table_default

    def _color_for(g):
        if g in color_map:
            return np.array(color_map[g], dtype=np.float32).reshape(1, 1, 3)
        return np.array((0.6, 0.7, 0.95), dtype=np.float32).reshape(1, 1, 3)

    overlay = np.zeros((H, W, 3), dtype=np.float32)

    # ---------------------------------------------------------
    # 4. 遺伝子ごとに Grid → 展開 → 平滑化 → 合成
    # ---------------------------------------------------------
    for g in gene_list:
        col = f"gene_{g}"
        if col not in df_aug.columns:
            continue

        vals_all = pd.to_numeric(df_aug[col], errors="coerce").to_numpy()
        vals = vals_all[valid]
        if vals.size == 0:
            continue

        Grid_sum = np.zeros((ny, nx), dtype=np.float32)
        Grid_cnt = np.zeros((ny, nx), dtype=np.float32)

        for xx, yy, vv in zip(xs, ys, vals):
            i, j = _grid_index(xx, yy)
            if 0 <= i < ny and 0 <= j < nx:
                Grid_sum[i, j] += float(vv)
                Grid_cnt[i, j] += 1.0

        Grid = np.zeros_like(Grid_sum)
        m = Grid_cnt > 0
        Grid[m] = Grid_sum[m] / Grid_cnt[m]

        Grid_offset = np.zeros((H, W), dtype=np.float32)
        try:
            for i in range(ny):
                for j in range(nx):
                    y0 = i * v + offset_y
                    x0 = j * v + offset_x
                    if (y0 < 0) or (x0 < 0) or (y0 + v > H) or (x0 + v > W):
                        continue
                    Grid_offset[y0:y0 + v, x0:x0 + v] = Grid[i, j]
        except Exception:
            pass

        sigma_px = max(3, int(round(v * 2.4)))
        if sigma_px % 2 == 0:
            sigma_px += 1

        Grid_sm = cv2.GaussianBlur(Grid_offset, (sigma_px, sigma_px), sigma_px * 2.6)
        Grid_n = _robust01(Grid_sm)

        color = _color_for(g)
        overlay += Grid_n[..., None].astype(np.float32) * color

    overlay = np.clip(overlay, 0.0, 1.0)

    # ---------------------------------------------------------
    # 5. マスク適用 → αブレンド
    # ---------------------------------------------------------
    M = (nuc_mask.astype(np.float32) / 255.0)[..., None]
    overlay_masked = overlay * M

    orig_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    alpha_map = np.clip(np.mean(overlay_masked, axis=2), 0.0, 1.0).astype(np.float32)

    alpha_min = 0.25
    alpha_max = 0.65
    alpha = np.clip(alpha_min + (alpha_max - alpha_min) * alpha_map, 0.0, 1.0)
    alpha3 = np.dstack([alpha, alpha, alpha])

    comp = overlay_masked * alpha3 + (orig_bgr.astype(np.float32) / 255.0) * (1.0 - alpha3)
    comp_u8 = np.clip(comp * 255.0, 0, 255).astype(np.uint8)

    if return_image:
        comp_rgb = cv2.cvtColor(comp_u8, cv2.COLOR_BGR2RGB)
        return Image.fromarray(comp_rgb)

    # legend
    legend_bgr = _add_color_legend_margin(
        comp_u8, gene_list, color_map, title="Virtual IHC (potentials)"
    )
    out_path_legend = str(Path(out_path).with_name("virtual_multicolor_ihc_with_legends.png"))
    cv2.imwrite(out_path_legend, legend_bgr)

    cv2.imwrite(out_path, comp_u8)
    return None
def _add_color_legend_margin(
    img_bgr: np.ndarray,
    gene_list: List[str],
    color_table: Dict[str, Tuple[float, float, float]],
    title: str = "Markers"
) -> np.ndarray:
    """
    右側に白マージンを追加し、四角＋遺伝子名の凡例を描画する。
    """
    H, W = img_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text_color = (0, 0, 0)
    sample_size = 20
    line_gap = 10
    left_pad = 10
    title_gap = 12

    max_text_width = 0
    for g in gene_list:
        (ts_w, ts_h), _ = cv2.getTextSize(g, font, font_scale, 1)
        max_text_width = max(max_text_width, ts_w)

    if title:
        (tt_w, tt_h), _ = cv2.getTextSize(title, font, font_scale * 0.9, 1)
        max_text_width = max(max_text_width, tt_w)

    margin_width = max_text_width + sample_size + left_pad * 3 + 10
    new_W = W + margin_width
    new_img = np.ones((H, new_W, 3), dtype=np.uint8) * 255

    new_img[:, :W] = img_bgr

    cursor_y = 30
    base_x = W + left_pad

    if title:
        cv2.putText(new_img, title, (base_x, cursor_y), font, font_scale * 0.9, text_color, 1)
        cursor_y += int(20 + title_gap)

    for g in gene_list:
        color_bgr = color_table.get(g, (0.6, 0.7, 0.95))
        col = tuple(int(255 * c) if 0.0 <= c <= 1.0 else int(c) for c in color_bgr)

        cv2.rectangle(
            new_img,
            (base_x, cursor_y - sample_size),
            (base_x + sample_size, cursor_y),
            col,
            thickness=-1,
        )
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
# =========================================================
# General Utilities for KDE Edge Bundling
# =========================================================

def minmax01(a: np.ndarray) -> np.ndarray:
    """
    Normalize array a to [0, 1].
    """
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo + 1e-12)


def dist_w(d: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian distance weight exp(-(d/sigma)^2 / 2).
    """
    return np.exp(-0.5 * (d / max(sigma, 1e-6)) ** 2)


def resample_polyline(P: np.ndarray, step: float) -> np.ndarray:
    """
    Resample the polyline P (N×2) uniformly with spacing 'step'.
    """
    if len(P) < 2:
        return P.copy()

    d = np.sqrt(np.sum(np.diff(P, axis=0) ** 2, axis=1))
    s = np.hstack([[0.0], np.cumsum(d)])
    if s[-1] < 1e-6:
        return P.copy()

    t = np.arange(0, s[-1], step)
    if t[-1] < s[-1]:
        t = np.hstack([t, s[-1]])

    x = np.interp(t, s, P[:, 0])
    y = np.interp(t, s, P[:, 1])
    return np.column_stack([x, y])


def laplacian_smooth(P: np.ndarray, alpha: float) -> np.ndarray:
    """
    Apply Laplacian smoothing on polyline P.
    """
    Q = P.copy()
    for i in range(1, len(P) - 1):
        Q[i] = P[i] + alpha * (P[i - 1] - 2 * P[i] + P[i + 1])
    return Q


def rasterize_points(Ps: List[np.ndarray], W: int, H: int) -> np.ndarray:
    """
    Rasterize multiple polylines into density image D[H, W].
    """
    D = np.zeros((H, W), float)
    for P in Ps:
        ix = np.clip(P[:, 0].astype(int), 0, W - 1)
        iy = np.clip(P[:, 1].astype(int), 0, H - 1)
        D[iy, ix] += 1.0
    return D


def advect_points_on_density(
    Ps: List[np.ndarray],
    D: np.ndarray,
    iters: int,
    step: float,
    sigma: float
) -> List[np.ndarray]:
    """
    Move (advect) polylines along density gradient field.
    Used in KDE-based edge bundling.

    Parameters
    ----------
    Ps : list of polylines (N×2)
    D : density map
    iters : number of gradient-advection iterations
    step : move step size
    sigma : gaussian smoothing for density field

    Returns
    -------
    Ps_new : list of smoothed/advected polylines
    """
    from numpy import gradient

    den = gaussian_filter(D.astype(float), sigma)
    gy, gx = gradient(den.astype(float))

    H, W = D.shape
    Ps_new = []

    for P in Ps:
        Q = P.copy().astype(float)
        for _ in range(iters):
            xi = np.clip(Q[:, 0].astype(int), 0, W - 1)
            yi = np.clip(Q[:, 1].astype(int), 0, H - 1)

            vx = gx[yi, xi]
            vy = gy[yi, xi]

            norm = np.sqrt(vx * vx + vy * vy) + 1e-8
            Q[:, 0] = np.clip(Q[:, 0] + step * (vx / norm), 0, W - 1)
            Q[:, 1] = np.clip(Q[:, 1] + step * (vy / norm), 0, H - 1)

        Ps_new.append(Q)

    return Ps_new
# =========================================================
# render_bundle_overlay
# =========================================================

def render_bundle_overlay(
    base_img: Image.Image,
    df_trip: pd.DataFrame,
    field_cols: Tuple[str, str, str],
    out_path: str,
    params: Optional[Dict[str, Any]] = None,
    use_field_columns: bool = False,
    patch_width: Optional[int] = None,
) -> bool:
    """
    Render bundled XY / YZ directional paths on the base histology image.

    Parameters
    ----------
    base_img : PIL.Image or np.ndarray
        Original RGB image.
    df_trip : DataFrame
        Must contain columns ["x", "y", "gene_X", "gene_Y", "gene_Z"].
    field_cols : (str, str, str)
        Not used (legacy placeholder).
    out_path : str
        Output PNG path.
    params : dict
        {
            "bundle_mode": "mediated" or "converged",
            "relations": {
                "dir_XY": "up"/"down"/"neutral",
                "dir_YZ": "up"/"down"/"neutral",
                "phi_XY_signed": float,
                "phi_YZ_signed": float
            }
        }
    use_field_columns : bool
        (unused placeholder)
    patch_width : int
        (unused placeholder)

    Returns
    -------
    bool
        True if an overlay was created, False if insufficient data.
    """
    if df_trip is None or len(df_trip) < 4:
        return False

    # Default params
    P = DEFAULT_PARAMS.copy()
    if params is None:
        params = {}

    # Overwrite simple (non-dict) params
    for k, v in params.items():
        if k in P and not isinstance(v, dict):
            P[k] = v

    # Relations
    relations = params.get("relations", {}) or {}
    dir_XY = relations.get("dir_XY", "neutral")
    dir_YZ = relations.get("dir_YZ", "neutral")
    phi_XY_signed = relations.get("phi_XY_signed", None)
    phi_YZ_signed = relations.get("phi_YZ_signed", None)

    bundle_mode = params.get("bundle_mode", "mediated")

    # -----------------------------------------------------
    # Base image
    # -----------------------------------------------------
    if isinstance(base_img, Image.Image):
        base_rgb = np.array(base_img.convert("RGB"))
        base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    else:
        base_bgr = np.asarray(base_img).copy()
        if base_bgr.ndim != 3 or base_bgr.shape[2] != 3:
            raise ValueError("base_img must be RGB/BGR image.")

    H, W = base_bgr.shape[:2]

    # -----------------------------------------------------
    # Coordinates and gene values
    # -----------------------------------------------------
    required_cols = {"x", "y", "gene_X", "gene_Y", "gene_Z"}
    if not required_cols.issubset(df_trip.columns):
        return False

    xy = df_trip[["x", "y"]].to_numpy(float)
    gx = df_trip["gene_X"].to_numpy(float)
    gy = df_trip["gene_Y"].to_numpy(float)
    gz = df_trip["gene_Z"].to_numpy(float)

    mask_valid = (
        np.isfinite(xy).all(axis=1)
        & np.isfinite(gx)
        & np.isfinite(gy)
        & np.isfinite(gz)
    )
    xy = xy[mask_valid]
    gx = gx[mask_valid]
    gy = gy[mask_valid]
    gz = gz[mask_valid]

    if xy.shape[0] < 4:
        return False

    # -----------------------------------------------------
    # Weight fields for XY / YZ paths
    # -----------------------------------------------------
    w_xy = minmax01(gx) * minmax01(gy)
    w_yz = minmax01(gy) * minmax01(gz)

    if bundle_mode == "converged":
        w_xy = minmax01(gx) * minmax01(gz)
        w_yz = minmax01(gy) * minmax01(gz)

    # -----------------------------------------------------
    # Path generator
    # -----------------------------------------------------
    def _generate_paths(w: np.ndarray, mode_name: str) -> List[np.ndarray]:
        w = np.asarray(w, dtype=float)
        if np.all(~np.isfinite(w)) or np.nanmax(w) <= 0:
            return []

        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        if np.all(w == 0):
            return []

        # Thresholds
        if bundle_mode == "converged":
            seed_q = P["seed_q_converged"]
            low_q = P["low_q_converged"]
            noninc_budget = P["nonincreasing_budget_converged"]
            epsilon_down = P["epsilon_down_converged"]
        else:
            seed_q = P["seed_q"]
            low_q = P["low_q"]
            noninc_budget = P["nonincreasing_budget"]
            epsilon_down = P["epsilon_down"]

        thr_seed = np.quantile(w, seed_q)
        thr_low = np.quantile(w, low_q)

        idx_sorted = np.argsort(w)[::-1]
        seed_idx = idx_sorted[w[idx_sorted] >= thr_seed]
        if seed_idx.size == 0:
            return []

        # Build KNN
        neigh = NearestNeighbors(
            n_neighbors=min(P["knn_k"], xy.shape[0] - 1),
            algorithm="kd_tree"
        )
        neigh.fit(xy)

        rng_local = _rng(1234 + hash(mode_name) % 10000)
        paths = []

        for s in seed_idx:
            if len(paths) >= P["max_paths"]:
                break
            for _ in range(P["repeats_per_seed"]):
                if len(paths) >= P["max_paths"]:
                    break

                current = int(s)
                path = [xy[current].copy()]
                w_prev = w[current]
                budget = noninc_budget

                for step_i in range(P["max_steps"]):
                    if w[current] < thr_low:
                        break

                    dists, neigh_idx = neigh.kneighbors(
                        xy[current][None, :],
                        return_distance=True
                    )
                    neigh_idx = neigh_idx[0][1:]
                    dists = dists[0][1:]

                    if neigh_idx.size == 0:
                        break

                    w_nei = w[neigh_idx]
                    score = w_nei * dist_w(dists, P["sigma_dist"])

                    if P["top_m"] < score.size:
                        top_idx = np.argsort(score)[::-1][:P["top_m"]]
                    else:
                        top_idx = np.argsort(score)[::-1]

                    score_top = score[top_idx]
                    if np.all(score_top <= 0):
                        break
                    
                    # score_top から確率ベクトルを作る（安全版）
                    prob = np.power(score_top, P["tau_pow"])
                    prob = np.clip(prob, 0.0, None)
                    s = float(np.nansum(prob))
                    choice = None

                    if not np.isfinite(s) or s <= 0:
                        # 確率として成立しない → 一様乱択にフォールバック
                        choice = rng_local.integers(0, len(top_idx))
                    else:
                        prob = prob / s
                        
                        if epsilon_down > 0.0 and rng_local.random() < epsilon_down:
                            choice = rng_local.integers(0, len(top_idx))
                        else:
                            # CDF方式（確率の合計が1でなくてもエラーにならない）
                            cdf = np.cumsum(prob)
                            cdf[-1] = 1.0  # 最後を強制的に1.0にして丸め誤差を吸収
                            u = rng_local.random()
                            choice = np.searchsorted(cdf, u)
                    
                    nxt = int(neigh_idx[top_idx[choice]])
                    w_next = w[nxt]

                    if w_next + 1e-6 < w_prev:
                        budget -= 1
                        if budget < 0:
                            break
                    else:
                        budget = min(budget + 1, noninc_budget)

                    path.append(xy[nxt].copy())
                    current = nxt
                    w_prev = w_next

                if len(path) >= 3:
                    paths.append(np.vstack(path))

        if not paths:
            return []

        # Bundling (density advected path smoothing)
        paths_res = [resample_polyline(Pt, P["resample_step"]) for Pt in paths]

        for st in P["stages"]:
            D = rasterize_points(paths_res, W, H)
            paths_res = advect_points_on_density(
                paths_res,
                D,
                iters=st["iters"],
                step=st["step"],
                sigma=st["sigma"]
            )
            paths_res = [laplacian_smooth(Pt, P["smooth_alpha"]) for Pt in paths_res]

        return paths_res

    # Generate XY / YZ paths
    paths_xy = _generate_paths(w_xy, "XY")
    paths_yz = _generate_paths(w_yz, "YZ")

    if not paths_xy and not paths_yz:
        return False

    # -----------------------------------------------------
    # Density for line width
    # -----------------------------------------------------
    canvas = base_bgr.copy()

    if paths_xy:
        D_xy = rasterize_points(paths_xy, W, H)
        D_xy = gaussian_filter(D_xy, P["density_sigma_render"])
        D_xy_n = minmax01(D_xy)
    else:
        D_xy_n = None

    if paths_yz:
        D_yz = rasterize_points(paths_yz, W, H)
        D_yz = gaussian_filter(D_yz, P["density_sigma_render"])
        D_yz_n = minmax01(D_yz)
    else:
        D_yz_n = None

    # -----------------------------------------------------
    # Drawing
    # -----------------------------------------------------
    def _draw_paths(paths, Dn, color_rgba, sign=None):
        if not paths:
            return

        r, g, b, a = color_rgba
        base_col = np.array([b, g, r]) * 255.0

        if sign is not None and sign < 0:
            base_col *= 0.5

        for Pp in paths:
            if len(Pp) < 2:
                continue
            pts = Pp.astype(np.int32)

            if Dn is not None and P["width_by_density"]:
                xi = np.clip(pts[:, 0], 0, W - 1)
                yi = np.clip(pts[:, 1], 0, H - 1)
                dvals = Dn[yi, xi]
                d_mean = float(np.mean(dvals))
                lw = P["lw_base"] * (0.6 + 1.8 * d_mean)
            else:
                lw = P["lw_base"]

            lw_int = max(1, int(round(lw)))

            for i in range(len(pts) - 1):
                p0 = tuple(pts[i])
                p1 = tuple(pts[i + 1])

                tmp = np.zeros_like(canvas, dtype=np.uint8)
                cv2.line(
                    tmp,
                    p0,
                    p1,
                    color=tuple(base_col.astype(np.uint8).tolist()),
                    thickness=lw_int
                )
                mask = tmp > 0
                canvas[mask] = (
                    a * tmp[mask].astype(np.float32)
                    + (1.0 - a) * canvas[mask].astype(np.float32)
                ).astype(np.uint8)

    col_xy = P["color_XY"]
    col_yz = P["color_YZ"]
    sign_xy = np.sign(phi_XY_signed) if phi_XY_signed is not None else None
    sign_yz = np.sign(phi_YZ_signed) if phi_YZ_signed is not None else None

    _draw_paths(paths_xy, D_xy_n, col_xy, sign_xy)
    _draw_paths(paths_yz, D_yz_n, col_yz, sign_yz)

    # -----------------------------------------------------
    # Save output
    # -----------------------------------------------------
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)

    return True