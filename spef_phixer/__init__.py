"""SpeF-Phixer: downstream pipeline for spatial causal triplet analysis.

This package provides a minimal but functional implementation of the
Jupyter-oriented SpeF-Phixer pipeline:

- Load AI-detected cells (annotation.csv)
- Load scRNA-seq expression bank (cells_expression_with_classification.csv)
- Map expression profiles onto AI-derived cells
- Run bootstrap-based triplet consensus estimation
- Fit GAM models to classify converged / mediated triplets
- Generate simple overlay visualizations

Notes
-----
* This implementation is designed as a reference / demo pipeline.
  It intentionally avoids using any institution-specific dependencies.
* The true φ-mixing implementation from the production SpeF-Phixer
  codebase is not included here; instead, we use simple correlation-based
  scores as a placeholder for directed dependence.
* You are encouraged to replace these internals with your own
  φ-mixing and triplet scoring implementation.
"""


__all__ = [
    "pipeline",
    "mapping",
    "bootstrap",
    "gam_analysis",
    "overlay",
]

__version__ = "0.1.0"
