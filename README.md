# SpeF-Phixer

Spatial transcriptomics analysis pipeline for φ-mixing-based causal gene triplet discovery.

## Installation

### 1. Setup

```bash
# Create directory structure
mkdir spef_phixer
cd spef_phixer
```

### 2. Required Files

Place the following files in `spef_phixer/`:

```
spef_phixer/
├── __init__.py
├── scrna.py          # Original scrna.py (see below for required modification)
├── overlay.py        # Overlay generation functions
└── pipeline.py       # Main pipeline (provided)
```

### 3. Modify scrna.py

**IMPORTANT**: Add the following lines at the **top** of `scrna.py` (after any shebang/encoding lines):

```python
from __future__ import annotations
from typing import Any, Dict, List, Tuple, Optional
```

Example:
```python
##############################################################################
# sc-RNAseq mapping
##############################################################################

from __future__ import annotations
from typing import Any, Dict, List, Tuple, Optional

import os, itertools, math, warnings
...
```

## Usage

### 1. Create Configuration

Create `config.yaml`:

```yaml
DATA:
  df_all_classes: "../data/example_patch/annotation.csv"
  MODEL_DIR: "../data/example_patch"
  MARKING_LIST: null
  image_path: "../data/example_patch/patch_001.jpg"
  width: 802
  height: 802
  patch_width: 802
  um_per_pixel: 0.5
  Lev: {}

BOOTSTRAP:
  B: 300
  tau_consensus: 0.60
  seed_master: 20251031
  neighbor_topk: 80
  edge_percentile: 80
  path_score_threshold: 0.20
  topK_save: 8000
  bootstrap_frac: 0.8
  spatial_knn: 16
  w_asym: 0.7

OVERLAY:
  max_overlays_total: 500
  max_overlays_per_anchor: 30

OUTPUT:
  WORK_DIR: "../output/example_patch"
```

### 2. Run Pipeline

```python
from spef_phixer.pipeline import run_spef_phixer

result = run_spef_phixer("config.yaml")
```

## Output Files

The pipeline generates the following files in `WORK_DIR`:

```
output/example_patch/
├── phi_reports/
│   ├── consensus_triplets.csv
│   ├── representative_triplets.csv
│   ├── consensus_edges.csv
│   └── ...
└── overlays/
    ├── mediated/
    │   └── *.png
    └── converged/
        └── *.png
```

### Output Description

- **consensus_triplets.csv**: Triplets appearing in >= tau_consensus * B bootstraps
- **representative_triplets.csv**: Top-ranked triplets
- **consensus_edges.csv**: Consensus gene-gene edges
- **overlays/**: Visualization of triplet patterns

## Parameters

### Bootstrap Parameters

- `B`: Number of bootstrap iterations (default: 300)
- `tau_consensus`: Consensus threshold, range [0, 1] (default: 0.60)
  - Higher values = more stringent (fewer triplets)
  - Lower values = more permissive (more triplets)
- `neighbor_topk`: Number of neighbors per anchor gene (default: 80)
- `topK_save`: Top K triplets to save per bootstrap (default: 8000)

### Overlay Parameters

- `max_overlays_total`: Maximum total overlays to generate (default: 500)
- `max_overlays_per_anchor`: Maximum overlays per anchor gene (default: 30)

## Troubleshooting

### ImportError: No module named 'scrna'

- Ensure `scrna.py` is in the `spef_phixer/` directory
- Check that `__init__.py` exists

### NameError: name 'Any' is not defined

- Add type hints to the top of `scrna.py` (see Installation step 3)

### AttributeError: 'int' object has no attribute 'startswith'

- Check that all annotation columns have string names
- The pipeline automatically renames integer columns to `col_N`

## License

[Your License Here]
