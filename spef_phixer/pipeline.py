import yaml
import pandas as pd
from pathlib import Path
from typing import Dict, Any

from .mapping import map_expression_to_cells
from .bootstrap import run_bootstrap_triplets
from .gam_analysis import run_gam_for_triplets
from .overlay import generate_overlays


def _resolve_paths(config: Dict[str, Any], config_dir: Path) -> Dict[str, Any]:
    """Resolve relative paths in the config with respect to the config file.

    This allows users to run the pipeline from arbitrary working directories.
    """
    cfg = dict(config)  # shallow copy

    paths = cfg.get("paths", {})
    resolved_paths = {}
    for key, value in paths.items():
        if value is None:
            resolved_paths[key] = None
        else:
            p = Path(value)
            if not p.is_absolute():
                p = (config_dir / p).resolve()
            resolved_paths[key] = p
    cfg["paths"] = resolved_paths
    return cfg


def run_spef_phixer(config_path: str) -> None:
    """Run the full SpeF-Phixer downstream pipeline.

    Parameters
    ----------
    config_path : str
        Path to a YAML configuration file. Expected structure:

        paths:
          annotation_csv: "data/annotation.csv"
          scrna_expression_csv: "data/cells_expression_with_classification.csv"
          output_dir: "output/"

        bootstrap:
          n_bootstrap: 200
          min_cells_per_gene: 20

        gam:
          enable: true
          spline_basis: 10

        overlay:
          enable: true
          only_mediated_and_converged: true

        phi_mixing:
          threshold_edge: 0.02
          threshold_triplet: 0.05
    """
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    cfg = _resolve_paths(raw_cfg, config_dir=config_path.parent)

    paths = cfg.get("paths", {})
    annotation_csv = paths.get("annotation_csv")
    scrna_csv = paths.get("scrna_expression_csv")
    output_dir = paths.get("output_dir")

    if annotation_csv is None or scrna_csv is None or output_dir is None:
        raise ValueError("paths.annotation_csv, paths.scrna_expression_csv, and paths.output_dir must be set in the config.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Config loaded from: {config_path}")
    print(f"[INFO] Annotation CSV: {annotation_csv}")
    print(f"[INFO] scRNA expression CSV: {scrna_csv}")
    print(f"[INFO] Output directory: {output_dir}")

    # ------------------------------------------------------------------
    # 1. Load input tables
    # ------------------------------------------------------------------
    print("[INFO] Loading annotation...")
    anno = pd.read_csv(annotation_csv)

    print("[INFO] Loading scRNA expression bank...")
    scrna = pd.read_csv(scrna_csv)

    # ------------------------------------------------------------------
    # 2. Map scRNA expression profiles onto AI-derived cells
    # ------------------------------------------------------------------
    print("[INFO] Mapping expression profiles to AI-detected cells...")
    mapped_long = map_expression_to_cells(anno, scrna)
    mapped_long.to_csv(output_dir / "mapped_cells_long.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Bootstrap-based triplet consensus estimation
    # ------------------------------------------------------------------
    print("[INFO] Running bootstrap consensus for triplets...")
    bootstrap_cfg = cfg.get("bootstrap", {})
    triplet_results = run_bootstrap_triplets(
        mapped_long,
        n_bootstrap=int(bootstrap_cfg.get("n_bootstrap", 200)),
        min_cells_per_gene=int(bootstrap_cfg.get("min_cells_per_gene", 20)),
        edge_threshold=float(cfg.get("phi_mixing", {}).get("threshold_edge", 0.02)),
        triplet_threshold=float(cfg.get("phi_mixing", {}).get("threshold_triplet", 0.05)),
        work_dir=output_dir,
    )

    consensus_triplets = triplet_results["consensus_triplets"]
    representative_triplets = triplet_results["representative_triplets"]

    consensus_triplets.to_csv(output_dir / "consensus_triplets.csv", index=False)
    representative_triplets.to_csv(output_dir / "representative_triplets.csv", index=False)

    # ------------------------------------------------------------------
    # 4. GAM-based mediation / convergence analysis
    # ------------------------------------------------------------------
    gam_cfg = cfg.get("gam", {})
    if bool(gam_cfg.get("enable", True)) and not consensus_triplets.empty:
        print("[INFO] Running GAM analysis for consensus triplets...")
        gam_results = run_gam_for_triplets(
            mapped_long,
            consensus_triplets,
            spline_basis=int(gam_cfg.get("spline_basis", 10)),
            work_dir=output_dir,
        )
        gam_results.to_csv(output_dir / "gam_results.csv", index=False)
    else:
        print("[WARN] GAM analysis skipped (either disabled or no consensus triplets).")
        gam_results = None

    # ------------------------------------------------------------------
    # 5. Overlay generation
    # ------------------------------------------------------------------
    overlay_cfg = cfg.get("overlay", {})
    if bool(overlay_cfg.get("enable", True)) and gam_results is not None:
        print("[INFO] Generating overlays for converged / mediated triplets...")
        max_triplets = int(overlay_cfg.get("max_triplets_per_mode", 30))
        generate_overlays(
            anno_df=anno,
            mapped_long=mapped_long,
            gam_results=gam_results,
            out_dir=output_dir,
            max_triplets_per_mode=max_triplets,
        )
    else:
        print("[WARN] Overlay generation skipped (either disabled or no GAM results).")

    print("[DONE] SpeF-Phixer pipeline finished successfully.")
