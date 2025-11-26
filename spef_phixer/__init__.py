"""
SpeF-Phixer: Spatial transcriptomics causal gene triplet analysis
==================================================================

A pipeline for discovering causal gene triplets in spatial transcriptomics data
using φ-mixing analysis and bootstrap consensus estimation.

Main Components
---------------
- scrna.py: Core analysis engine (integrated mapping, bootstrap, GAM, overlay)
- pipeline.py: High-level pipeline interface with YAML configuration
- overlay.py: Visualization functions for spatial gene expression patterns

Basic Usage
-----------
```python
from spef_phixer.pipeline import run_spef_phixer

# Run complete pipeline from config
result = run_spef_phixer("config.yaml")

# Access results
consensus_triplets = result["triplets"]
consensus_edges = result["edges"]
mapped_cells = result["rep_cells"]
```

Configuration
-------------
Create a YAML config file with the following structure:

```yaml
DATA:
  df_all_classes: "path/to/annotation.csv"
  MODEL_DIR: "path/to/model_dir"
  image_path: "path/to/image.jpg"
  width: 802
  height: 802
  patch_width: 802
  um_per_pixel: 0.5

BOOTSTRAP:
  B: 300
  tau_consensus: 0.60
  neighbor_topk: 80

OUTPUT:
  WORK_DIR: "path/to/output"
```

Output Files
------------
- consensus_triplets.csv: High-confidence gene triplets
- representative_triplets.csv: Top-ranked triplets
- consensus_edges.csv: Gene-gene regulatory edges
- overlays/: Spatial visualization images

Notes
-----
- This package uses the original scrna.py implementation
- Requires modification of scrna.py for Windows compatibility
  (see README.md for details)
- Generates spatial overlays when image is provided

Version
-------
0.1.0
"""

from .pipeline import run_spef_phixer

__all__ = [
    "run_spef_phixer",
]

__version__ = "1.0.0"
