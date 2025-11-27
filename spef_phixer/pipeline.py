"""
SpeF-Phixer Pipeline
====================

Clean and professional pipeline for spatial transcriptomics analysis.

Requirements:
    - Place original scrna.py in spef_phixer/ directory
    - Add type hints to scrna.py (at the top):
        from __future__ import annotations
        from typing import Any, Dict, List, Tuple, Optional
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import os
import pandas as pd
from yaml import safe_load
from PIL import Image

import json


def run_spef_phixer(config_path: str) -> Dict[str, Any]:
    """
    Run the complete SpeF-Phixer pipeline.
    
    Parameters
    ----------
    config_path : str
        Path to YAML configuration file
    
    Returns
    -------
    result : dict
        Pipeline results from scrna_mapping_bootstrap
        (plus GAM results under result["gam"], if successfully computed)
    """
    
    # Import scrna module
    try:
        from . import scrna
    except ImportError:
        import scrna
    
    # Load configuration
    with open(config_path, "r", encoding="utf-8") as f:
        config = safe_load(f)
    
    # Extract parameters
    data_cfg = config.get("DATA", {})
    bootstrap_cfg = config.get("BOOTSTRAP", {})
    overlay_cfg = config.get("OVERLAY", {})
    output_cfg = config.get("OUTPUT", {})
    
    # Data parameters
    df_path = data_cfg["df_all_classes"]
    MODEL_DIR = data_cfg["MODEL_DIR"]
    MARKING_LIST = data_cfg.get("MARKING_LIST", None)
    image_path = data_cfg.get("image_path", None)
    width = data_cfg.get("width", 802)
    height = data_cfg.get("height", 802)
    w = data_cfg.get("patch_width", width)
    v = data_cfg.get("v", w)
    um_per_pixel = data_cfg.get("um_per_pixel", 0.5)
    Lev = data_cfg.get("Lev", {})
    
    # Bootstrap parameters (original defaults)
    B = bootstrap_cfg.get("B", 300)
    tau_consensus = bootstrap_cfg.get("tau_consensus", 0.60)
    seed_master = bootstrap_cfg.get("seed_master", 20251031)
    neighbor_topk = bootstrap_cfg.get("neighbor_topk", 80)
    edge_percentile = bootstrap_cfg.get("edge_percentile", 80)
    path_score_threshold = bootstrap_cfg.get("path_score_threshold", 0.20)
    topK_save = bootstrap_cfg.get("topK_save", 8000)
    bootstrap_frac = bootstrap_cfg.get("bootstrap_frac", 0.8)
    spatial_knn = bootstrap_cfg.get("spatial_knn", 16)
    w_asym = bootstrap_cfg.get("w_asym", 0.7)
    
    # Overlay parameters
    max_overlays_total = overlay_cfg.get("max_overlays_total", 500)
    max_overlays_per_anchor = overlay_cfg.get("max_overlays_per_anchor", 30)
    
    # Output
    work_dir = output_cfg.get("WORK_DIR", "./output/example_patch")
    #scrna.WORK_DIR = str(WORK_DIR)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    
    # Load image
    img = None
    if image_path:
        try:
            img_path = Path(image_path)
            if not img_path.is_absolute():
                img_path = Path(config_path).parent / img_path
            
            if img_path.exists():
                img = Image.open(img_path)
                print(f"[PIPELINE] Loaded image: {img_path} (size: {img.size})")
            else:
                print(f"[PIPELINE][WARNING] Image not found: {img_path}")
        except Exception as e:
            print(f"[PIPELINE][ERROR] Failed to load image: {e}")
    
    # Load annotation
    print("\n=== Loading annotation ===")
    df_all_classes = pd.read_csv(df_path, sep="\t", header=None, encoding="utf-8")
    
    ncols = df_all_classes.shape[1]
    print(f"[PIPELINE] Shape: {df_all_classes.shape}")
    
    # Rename columns
    rename_map = {}
    if ncols >= 1: rename_map[0] = "x"
    if ncols >= 2: rename_map[1] = "y"
    if ncols >= 3: rename_map[2] = "pred"
    if ncols >= 4: rename_map[3] = "prob"
    for i in range(4, ncols):
        rename_map[i] = f"col_{i}"
    
    if rename_map:
        df_all_classes = df_all_classes.rename(columns=rename_map)
        print(f"[PIPELINE] Columns: {list(rename_map.values())}")
    
    # Run bootstrap pipeline
    print("\n=== Running bootstrap (SpeF-Phixer) ===")
    print(f"[PIPELINE] B={B}, tau_consensus={tau_consensus}, neighbor_topk={neighbor_topk}")
    
    try:
        result = scrna.scrna_mapping_bootstrap(
            img=img,
            df_all_classes=df_all_classes,
            width=width,
            height=height,
            Lev=Lev,
            MODEL_DIR=MODEL_DIR,
            MARKING_LIST=MARKING_LIST,
            um_per_pixel=um_per_pixel,
            w=w,
            v=v,
            work_dir=work_dir,
            B=B,
            seed_master=seed_master,
            tau_consensus=tau_consensus,
            neighbor_topk=neighbor_topk,
            edge_percentile=edge_percentile,
            path_score_threshold=path_score_threshold,
            topK_save=topK_save,
            max_overlays_total=max_overlays_total,
            max_overlays_per_anchor=max_overlays_per_anchor,
            bootstrap_frac=bootstrap_frac,
            spatial_knn=spatial_knn,
            w_asym=w_asym,
            n_jobs=1,  # Force single-threaded execution on Windows to avoid
                       # multiprocessing spawn hang issues in Jupyter
        )
    except Exception as e:
        print(f"\n[PIPELINE][ERROR] {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print("\n=== Bootstrap completed ===")
    
    try:
        df_expr = result.get("rep_cells", None)
        df_triplets = result.get("triplets", None)
        
        if df_expr is None or df_triplets is None:
            print("[PIPELINE][GAM] rep_cells or triplets not found in result. Skipping GAM.")
        elif len(df_triplets) == 0:
            print("[PIPELINE][GAM] consensus triplets is empty. Skipping GAM.")
        else:
            print("\n=== Running GAM on consensus triplets ===")
            # Ensure output directory exists
            phi_dir = Path(WORK_DIR) / "phi_reports"
            phi_dir.mkdir(parents=True, exist_ok=True)
            
            gam_out_csv = phi_dir / "consensus_triplets_gam.csv"
            
            gam_df = scrna.run_gam_on_consensus_triplets(
                df_expr=df_expr,
                df_consensus_triplets=df_triplets,
                gene_prefix="gene_",
                anchor_gene_for_orientation="EPCAM",  # orientation anchor
                filter_top={"col": "pi", "min": 0.60},
                lam=1.0,
                n_splines=8,
                B=20,
                K=40,
                rng=42,
                p_thresh=0.05,
                dAIC_thresh=2.0,
                support_thresh=0.6,
                out_csv=str(gam_out_csv),
                work_dir=str(WORK_DIR),
                img=img,
                patch_width=w,
            )
            
            # Store GAM result inside pipeline output
            result["gam"] = gam_df
            print("[PIPELINE][GAM] Finished GAM and overlay generation.")
    
    except Exception as e:
        print(f"[PIPELINE][GAM][WARN] GAM step failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== Completed (bootstrap + GAM) ===")
    return result
