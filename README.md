# SpeF-Phixer v1.0.0

Spatial transcriptomics analysis pipeline for φ-mixing-based causal gene triplet discovery.

## Features

- Bootstrap-based consensus triplet discovery
- φ-mixing causal analysis
- Spatial overlay visualization
- Cross-platform support (Windows, Linux, macOS)

## Requirements

- Python 3.8 (recommended; development and testing are performed on Python 3.8)

## Installation

### 1. Setup

```bash
pip install spef-phixer
```

Or install from source:

```bash
git clone https://github.com/nagasakatoru/spef-phixer-jupyter
cd spef-phixer
pip install -e .
```

### 2. Required Files

The package includes all necessary files:

```
spef_phixer/
├── __init__.py
├── scrna.py          # Core analysis engine (included in package)
└── pipeline.py       # Main pipeline
```

### 3. Quick Start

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
  B: 10         # original 300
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

### 4. Run Pipeline

```python
from spef_phixer.pipeline import run_spef_phixer

result = run_spef_phixer("config.yaml")
```

## Usage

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

### ValueError: cannot find context for 'fork'

**Windows only**: This occurs because Windows doesn't support `fork` multiprocessing.

**Solution**: Modify line ~3835 in `scrna.py`:
```python
# Change from:
ctx = get_context("fork")

# To:
import sys
ctx = get_context("spawn" if sys.platform == "win32" else "fork")
```

Or run: `python patch_windows.py spef_phixer/scrna.py`

### ImportError: No module named 'scrna'

- Ensure `scrna.py` is in the `spef_phixer/` directory
- Check that `__init__.py` exists

### NameError: name 'Any' is not defined

- Add type hints to the top of `scrna.py` (see Installation step 3)

### AttributeError: 'int' object has no attribute 'startswith'

- Check that all annotation columns have string names
- The pipeline automatically renames integer columns to `col_N`

## License

This work is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

**Key terms:**
- ✅ **Attribution**: You must give appropriate credit
- ✅ **Academic/Research use**: Freely permitted
- ❌ **Commercial use**: Not permitted without permission

For the full license text, see [LICENSE](LICENSE) or visit:
https://creativecommons.org/licenses/by-nc/4.0/

## Citation

If you use SpeF-Phixer in your research, please cite:

```bibtex
@software{spef_phixer,
  title={SpeF-Phixer: Spatial transcriptomics causal gene triplet analysis},
  author={Toru Nagasaka},
  year={2025},
  version={1.0.0},
  url={https://github.com/nagasakatoru/spef-phixer-jupyter}
}
```
