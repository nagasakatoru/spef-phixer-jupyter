# SpeF-Phixer v1.2.2

**Spatially-extended Flow Phixer (SpeF-Phixer)** is a framework for spatially resolved directional gene-dependency and gene-triplet inference based on φ-mixing.

SpeF-Phixer can be used in two input modes:

1. **Direct spatial transcriptomics analysis** using measured expression values and spatial coordinates, including **10x Genomics Xenium** and **Visium HD** data.
2. **WSI-based analysis** using spatial expression reconstructed upstream from histopathology-derived cell coordinates and single-cell RNA-seq reference profiles.

The WSI–scRNA-seq expression-reconstruction procedure is an upstream data-reconstruction step and is not required by the SpeF-Phixer core.

## Features

- Direct analysis of measured **10x Xenium** data
- Direct analysis of measured **10x Visium HD** data
- Platform-independent spatial representation based on expression values and coordinates
- Spatial gene-field construction
- Directional φ-mixing analysis
- Anchor-specific candidate-neighbor screening
- Directional gene-triplet inference
- Bootstrap-based consensus triplet discovery
- Optional GAM-based mediated/convergent classification
- Spatial path-drawing analysis
- Public spatial-transcriptomics dataset downloader
- WSI-based reconstructed-expression workflow
- Cross-platform support (Windows, Linux, macOS)

## Requirements

- Python >= 3.8
- Python 3.10–3.12 are listed as supported package classifiers
- For Xenium / Visium HD loading, the current adapter uses `h5py`, `numpy`, `scipy`, `pandas`, and `pyarrow`

## Installation

### 1. Install from source

```bash
git clone https://github.com/nagasakatoru/spef-phixer-jupyter
cd spef-phixer-jupyter
pip install -e .
```

### 2. Package layout

The `spef_phixer/` package includes the core analysis and direct spatial-transcriptomics workflow:

```text
spef_phixer/
├── __init__.py
├── scrna.py            # Core SpeF-Phixer analysis engine
├── pipeline.py         # WSI-based high-level pipeline interface
├── io_spatial.py       # Xenium / Visium HD loaders
├── patch_select.py     # Spatial region and interface-patch selection
├── real_data.py        # Direct measured spatial-transcriptomics analysis
├── patch_cohort.py     # Microenvironment-stratified patch cohorts
├── he_overlay.py       # Post-Xenium H&E cropping and path overlays
├── download_data.py    # Public dataset downloader
├── datasets.yaml       # Public dataset registry
├── experiment_b.py     # Mapping-related uncertainty analysis
├── experiment_c.py     # Spatial-decay kernel sensitivity analysis
├── experiment_d.py     # Spatial/expression perturbation analysis
└── add_pdr.py          # Path-drawing-rate utilities
```

## Direct spatial transcriptomics analysis

SpeF-Phixer can operate directly on measured spatial transcriptomics data without WSI–scRNA-seq expression reconstruction or cell densification.

A spatial unit is:

- an individual **cell** for Xenium;
- a spatial **bin** for Visium HD.

The direct workflow loads measured expression and coordinates, selects spatial regions, constructs spatial gene fields, and runs the same downstream SpeF-Phixer inference framework.

### Supported platforms

#### 10x Xenium

The loader supports standard Xenium output directories containing files such as:

```text
cell_feature_matrix.h5
cells.parquet
```

The cell centroid coordinates are used as spatial coordinates.

#### 10x Visium HD

The loader supports standard Visium HD binned outputs, including:

```text
binned_outputs/
└── square_008um/
    ├── filtered_feature_bc_matrix.h5
    └── spatial/
        └── tissue_positions.parquet
```

The default bin size is **8 µm**. Other available bin sizes can be selected with `--bin-um`.

### Inspect a spatial dataset

```bash
python -m spef_phixer.io_spatial \
  --path /path/to/dataset/raw \
  --platform xenium
```

For Visium HD:

```bash
python -m spef_phixer.io_spatial \
  --path /path/to/dataset/raw \
  --platform visium_hd \
  --bin-um 8
```

If the platform can be inferred from the directory structure, `--platform` may be omitted.

### Run SpeF-Phixer directly on Xenium

```bash
python -m spef_phixer.real_data \
  --path /path/to/xenium/outs \
  --out ./results/xenium_crc \
  --platform xenium \
  --top-n 8 \
  --B 200
```

### Microenvironment-stratified cohorts

`select_interface_patches` ranks tiles by one criterion, so every patch it returns is
the same kind of place. That suits Experiment A, but a cross-patch model such as
`dcg.py` is estimating how regulatory structure *differs* between microenvironments
and needs variety: its synthetic validation used eighteen patches across six
microenvironments, several patches each.

`--select cohort` labels every tile by composition and takes `--per-menv` patches from
each microenvironment:

```bash
python -m spef_phixer.real_data \
  --path /path/to/xenium/outs \
  --out ./results/cohort \
  --platform xenium \
  --select cohort --panels liver --per-menv 3 --min-nodes 60 \
  --anchors config/anchors_liver_biliary.txt
```

The rules are thresholds on compartment fractions rather than a clustering, so a
cohort can be described from the thresholds alone: `epi_dominant`, `immune_dominant`,
`stroma_dominant`, `parenchyma_dominant`, the `epi_immune`, `epi_stroma` and
`epi_parenchyma` interfaces, and `mixed` as a catch-all (`--drop-mixed` skips it).
They live in `MICROENVIRONMENTS` in `patch_cohort.py`.

`--panels liver` adds a hepatocyte type (HNF4A, APOA1, CYP3A4, APOA2, TTR, TF) for
selection only; `DEFAULT_PANELS` is left alone, so cell typing for existing datasets
is unchanged.

Tile size sets a floor on what parenchyma can reach. A 146.766 um tile is 0.0215 mm²,
so the default `--min-nodes 150` means about 6,970 cells/mm²; hepatocytes are 20-30 um
across and only 30-68 fit in a tile, so a parenchymal microenvironment needs
`--min-nodes` near 60. Every run prints how many tiles each microenvironment would
yield at 40, 60, 80, 100 and 150, so the threshold can be chosen from the data.

`selected_patches.csv` gains a `menv` column in this mode, so the cohort's makeup
reads from one table; the column is absent under `--select interface`, where there is
no microenvironment to report.

The run writes `menv_of_patch.json` next to the patch directories, keyed by the
directory name — exactly the `patch_id` `dcg.py` derives from `patch_dir.name`. Only
patches that produced output are listed, since `dcg.py` raises on a missing id:

```bash
python dcg.py --root_dir ./results/cohort --out_dir ./results/dcg \
  --menv_of_patch_file ./results/cohort/menv_of_patch.json
```

`patch_cohort.py` also runs on its own, to inspect the thresholds before committing to
a long run:

```bash
python -m spef_phixer.patch_cohort \
  --path /path/to/xenium/outs --panels liver --min-nodes 60 --out ./cohort_qc
```

### Anchor genes

Neighbour selection starts from the anchor panel, so a cell type with no anchor of
its own is effectively invisible to the triplet search. `DEFAULT_ANCHORS` in
`real_data.py` is the manuscript's colorectal panel; on a liver section it carries no
hepatocyte marker at all, which leaves normal parenchyma unanchored.

`--anchors` takes either a file or a comma-separated list:

```bash
python -m spef_phixer.real_data \
  --path /path/to/xenium/outs \
  --out ./results/liver \
  --platform xenium \
  --anchors config/anchors_liver_biliary.txt
```

```bash
  --anchors EPCAM,KRT19,HNF4A,CD8A,COL1A1
```

The file format is one gene per line — the same one `_load_anchor_genes_from_model_dir`
reads for the WSI path — with `#` comments and blank lines allowed, so a panel can
carry the reasoning behind it. Genes a dataset lacks are dropped with a warning, which
makes a file safe to reuse across panels; the run prints how many of the requested
anchors survived. `config/anchors_liver_biliary.txt` ships a 20-gene liver and biliary
panel checked against the Xenium Human Multi-Tissue and Cancer panel with the liver
add-on. Omit the option and the colorectal default applies, unchanged.

### Draw triplet paths on the post-Xenium H&E

A Xenium run that was re-stained after imaging ships the brightfield H&E as an
extra OME-TIFF next to the standard `morphology*.ome.tif` files, together with an
affine written by Xenium Explorer (`*_imagealignment.csv`). Given both, Experiment A
resamples the H&E for each selected patch onto the manuscript's pixel grid and renders
the bundle paths on it.

```bash
python -m spef_phixer.real_data \
  --path /path/to/xenium/outs \
  --out ./results/xenium_he \
  --platform xenium \
  --he-image     /path/to/xenium/outs/SAMPLExenium.ome.tif \
  --he-alignment "/path/to/xenium/outs/H&E_SAMPLE_imagealignment.csv" \
  --he-top 12
```

`he_overlay.py` also runs on patches that have already been computed, so results
produced before this step need no rerun:

```bash
python -m spef_phixer.he_overlay \
  --xenium-dir /path/to/xenium/outs \
  --he-image   /path/to/xenium/outs/SAMPLExenium.ome.tif \
  --alignment  "/path/to/xenium/outs/H&E_SAMPLE_imagealignment.csv" \
  --result-dir ./results/xenium_he/patch_00_SAMPLE_x006_y013 \
  --top 12
```

Node coordinates are Xenium microns while the affine relates H&E pixels to Xenium
pixels, so the two are chained through `pixel_size` in `experiment.xenium`. Crop and
resample happen in a single affine, so reflection, rotation and scale are applied once
and the output grid comes out axis-aligned in microns at `--he-target-um-per-px`
(default 0.183 um/px, the 802 px x 0.183 um patch of `patch_select`). That is the
resolution the upstream WSI analysis is normalised to, so overlays from either path
share one pixel grid.

The source resolution is read from the OME metadata (`PhysicalSizeX`), falling back to
the TIFF resolution tags and then to the alignment matrix. It decides which pyramid
level to warp from: `--he-level` is chosen automatically as the coarsest level still at
least as fine as the target, so the warp downsamples where it can. Each run prints the
declared and the alignment-derived resolution side by side; a disagreement beyond 5%
is flagged, and the alignment wins, because that is what actually registers the two
images.

The alignment is also checked for shear and axis anisotropy. A reflection or rotation
is fine — distances survive a similarity transform up to one factor — but real shear
would distort the spatial fields, so it is reported as a warning.

The CSV does not record which way it maps; `--he-direction auto` (the default)
transforms the whole Xenium field and keeps the reading whose footprint matches the
H&E dimensions. Pass `he2xen` or `xen2he` to force it. Each run prints both candidates
with their implied resolution and fit, and writes `overlays/_patch_he.png` — the bare
resampled patch — so the registration can be checked before reading the overlays.

`render_bundle_overlay` composites the three genes' expression additively into the
red, green and blue channels. On a pink H&E the red channel has no headroom left, so
gene X disappears while Y and Z read fine; the background is therefore desaturated
before the paths are drawn. `--he-desaturate` controls how much colour is drained —
0 keeps the H&E as scanned, 1 is plain grey, and the default 0.7 keeps enough
eosin/haematoxylin contrast to recognise the tissue. `_patch_he.png` is always written
as scanned.

Registration is measured rather than eyeballed. Each run writes
`overlays/_patch_cells.png`, the patch with every cell centroid marked, and reports how
well the centroids land on nuclei -- haematoxylin stains nuclei dark, so registered
centroids should fall closer to them than arbitrary points in the same patch do. That
chance level is reported beside the result, because in dense tissue something dark is
always nearby and the raw distance on its own means nothing. `--no-qc` skips the step.

Read the verdict with one caveat: `cells.parquet` holds centroids of the *cell*, not the
nucleus, so even exact registration leaves a gap of a few micrometres in large or
polarised cells. `at chance` means the overlay is misregistered; `good` does not prove
registration is exact, because that cell-to-nucleus gap is folded into the same number.

Overlays land in the same layout the core pipeline uses:
`overlays/mediated/{X}_{Y}_{Z}.png`, `overlays/converged/{X}_{Y}_{Z}.png`, and copies
of RegNetwork-backed triplets in `overlays/both_true/`. Those three directories are
cleared before writing, so runs with different parameters do not pile up; pass
`--he-no-clear` to keep earlier output.

Reading the H&E needs `tifffile`, which is a plain install requirement.

If `zarr` happens to be importable, large pyramidal OME-TIFFs are read
region-by-region instead of a whole level at a time; without it the level is
decoded in full, which costs memory and time but changes nothing else. `zarr` is
deliberately absent from both `install_requires` and `requirements.txt`, because its
`numcodecs` dependency resolves to numpy 2.x and so silently breaks the `numpy<2.0`
pin this package needs. Install it only with pins that hold that line:

```bash
pip install "numpy==1.23.5" "numcodecs==0.12.1" "zarr==2.17.2"
```

Use `--he-level` to override the automatic pyramid level, and `--he-pad-um` to widen
the crop around each patch.

### Run SpeF-Phixer directly on Visium HD

```bash
python -m spef_phixer.real_data \
  --path /path/to/visium_hd \
  --out ./results/visium_hd_crc \
  --platform visium_hd \
  --bin-um 8 \
  --top-n 8 \
  --B 200
```

Important command-line options include:

```text
--patch-um
--top-n
--min-nodes
--tumor-frac-min
--immune-frac-min
--B
--n-jobs
--no-gam
--no-pdr
--pdr-max-per-mode
--resume
--dataset-id
```

The current direct-analysis defaults include 200 bootstrap iterations, eight selected patches, a minimum of 150 spatial units per patch, a tumor fraction threshold of 0.20, and an immune fraction threshold of 0.10.

## Public example datasets

The repository includes `spef_phixer/datasets.yaml`, which currently registers public 10x Genomics datasets used for direct spatial-transcriptomics analyses:

- `xenium_10x_crc` — Xenium Human Colorectal Cancer
- `xenium_10x_colon` — Xenium Human Colon
- `visium_hd_10x_crc` — Visium HD Human Colorectal Cancer

### List registered datasets

```bash
python -m spef_phixer.download_data --list
```

### Download one dataset

```bash
python -m spef_phixer.download_data \
  --dataset xenium_10x_crc \
  --out ./data/public
```

For Visium HD:

```bash
python -m spef_phixer.download_data \
  --dataset visium_hd_10x_crc \
  --out ./data/public
```

The downloader stores each dataset under:

```text
data/public/<dataset_id>/
├── raw/
└── dataset_meta.json
```

The registered 10x datasets are large; downloads may require multiple gigabytes of disk space.


## Reproducing validation and sensitivity analyses

The repository also includes analysis modules used for the validation and sensitivity analyses reported in the manuscript. These analyses are separate from the standard SpeF-Phixer workflow and are intended primarily for reproducibility and methodological evaluation.

### Analysis A — Direct measured spatial transcriptomics

Direct application of SpeF-Phixer to measured Xenium and Visium HD data is implemented in:

```text
spef_phixer/real_data.py
```

This analysis bypasses WSI–scRNA-seq expression reconstruction and uses measured spatial expression values and coordinates directly.

The main demonstration notebook is:

```text
notebooks/spef_phixer_demo_with_gam.ipynb
```

The validation and sensitivity analyses are collected in a single notebook:

```text
notebooks/validation/spef_phixer_validation.ipynb
```

This notebook provides the reproducibility workflow for Analyses B, D, and C,
together with the exploratory patch-number stability analysis described below.

### Analysis B — Mapping-related uncertainty

Mapping-related uncertainty is evaluated with:

```text
spef_phixer/experiment_b.py
```

This analysis compares directly measured spatial expression (**REAL**) with a mapping-analogue reconstruction (**MAPPED**) generated on the same spatial coordinates. It evaluates:

- REAL–MAPPED spatial-gene-field similarity using Pearson and Spearman correlations;
- REAL–MAPPED directed consensus-edge overlap using Jaccard similarity;
- REAL–REAL reproducibility across independent bootstrap seeds;
- REAL-subset–REAL-subset stability after independent spatial-unit subsampling;
- MAPPED–MAPPED reproducibility across independently generated reconstructions.

REAL-derived edges are treated as finite-sample inferences rather than as biological ground truth.

### Analysis D — Spatial and expression-reconstruction perturbations

Perturbation analysis is implemented in:

```text
spef_phixer/experiment_d.py
```

The analysis compares the measured reference with perturbations including:

- random permutation of spatial coordinates;
- stochastic reassignment of complete expression profiles within the same proxy subtype;
- subtype-averaged expression;
- an extreme information-loss condition.

Directed edge-set overlap is summarized by Jaccard similarity, and directional agreement is evaluated among edges shared with the measured reference.

### Analysis C — Spatial-decay kernel sensitivity

Spatial-decay sensitivity analysis is implemented in:

```text
spef_phixer/experiment_c.py
```

The same selected spatial regions can be analyzed using:

- inverse-square weighting;
- inverse-distance weighting;
- exponential decay;
- Gaussian decay;
- no spatial aggregation.

The kernel analysis is intended to quantify how the spatial-decay formulation affects inferred edge identity and directional φ-mixing values. No kernel is treated as biological ground truth.

### Exploratory patch-number stability

Patch-number stability is a post hoc analysis of per-patch consensus triplets obtained from the direct spatial-transcriptomics workflow. It does not require rerunning SpeF-Phixer inference.

The analysis evaluates:

- discovery saturation as additional spatial regions are integrated;
- convergence of recurrent edge-support profiles;
- reproducibility between independent groups of spatial patches.

This analysis is intended to assess whether recurrent network features become more stable as evidence is accumulated across multiple spatial regions.

### Recommended interpretation of validation analyses

These analyses evaluate different sources of uncertainty and sensitivity rather than establishing a single definitive regulatory network. In particular:

- direct spatial-transcriptomics analysis tests SpeF-Phixer independently of WSI–scRNA-seq reconstruction;
- mapping analysis evaluates uncertainty introduced by upstream expression reconstruction;
- perturbation analysis distinguishes sensitivity to spatial organization from sensitivity to reconstructed expression;
- kernel analysis evaluates dependence on the spatial weighting formulation;
- patch-number analysis evaluates the stability of recurrent network features across spatial regions.

Accordingly, individual edges inferred from a single spatial region should be interpreted cautiously. Recurrent edges, triplets, and higher-order motifs supported across multiple regions provide a more appropriate basis for downstream biological hypothesis generation.

## WSI-based reconstructed-expression workflow

The original WSI-based workflow remains available through `spef_phixer.pipeline`.

In this mode, histopathology-derived cell coordinates and cell-type predictions are combined upstream with single-cell RNA-seq reference profiles to reconstruct spatial expression data. The reconstructed spatial expression is then supplied to the SpeF-Phixer core.

### Configuration example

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
  B: 10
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

### Run the WSI-based pipeline

```python
from spef_phixer.pipeline import run_spef_phixer

result = run_spef_phixer("config.yaml")
```

## Output files

Depending on the workflow and enabled analyses, SpeF-Phixer generates consensus triplet and edge tables and optional downstream GAM/PDR/visualization outputs.

The WSI-based pipeline uses a `WORK_DIR` layout including:

```text
output/example_patch/
├── phi_reports/
│   ├── consensus_triplets.csv
│   ├── representative_triplets.csv
│   ├── consensus_edges.csv
│   └── ...
└── overlays/
    ├── _patch_he.png
    ├── _patch_cells.png
    ├── mediated/
    │   └── *.png
    ├── converged/
    │   └── *.png
    └── both_true/
        └── *.png
```

### Core output description

- **consensus_triplets.csv**: bootstrap-supported directed triplets
- **representative_triplets.csv**: representative/top-ranked triplets
- **consensus_edges.csv**: consensus directed gene-gene edges
- **GAM outputs**: optional mediated/convergent classification results
- **PDR outputs**: optional spatial path-drawing results
- **overlays/**: optional spatial visualization outputs
- **overlays/both_true/**: copies of the overlays whose XY and YZ edges are both in
  RegNetwork
- **overlays/_patch_he.png**: the resampled H&E patch on its own, colour as scanned,
  for checking registration before reading the overlays
- **overlays/_patch_cells.png**: the same patch with every cell centroid marked, to
  see whether the centroids land on nuclei

## Core parameters

### Bootstrap parameters

- `B`: number of bootstrap iterations
- `tau_consensus`: consensus support threshold
- `neighbor_topk`: number of candidate neighbors per anchor gene
- `topK_save`: maximum number of top-ranked triplets retained per bootstrap
- `bootstrap_frac`: fraction used in bootstrap resampling
- `path_score_threshold`: minimum directional chain score
- `w_asym`: weight applied to directional asymmetry in chain scoring

The exact defaults may differ between workflows; command-line help and configuration values should be treated as authoritative for the selected analysis mode.

## Interpretation

SpeF-Phixer infers **spatially contextualized directional statistical dependencies**. These relationships should be interpreted as candidate regulatory structures for hypothesis generation rather than as experimentally established molecular causal mechanisms.

Individual inferred edges may depend on spatial sampling, expression reconstruction, and spatial-decay formulation. Recurrent edges, triplets, and higher-order motifs supported across multiple spatial regions can therefore be especially informative.

## Troubleshooting

### ImportError: No module named 'scrna'

- Ensure `scrna.py` is in the `spef_phixer/` directory.
- Ensure `__init__.py` exists.
- Prefer installing the repository with `pip install -e .`.

### Missing HDF5 support

The Xenium and Visium HD loaders require `h5py`.

```bash
pip install h5py
```

### Parquet-reading errors

Xenium and Visium HD metadata commonly use Parquet files. Ensure `pyarrow` is installed:

```bash
pip install pyarrow
```

## License

This work is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

**Key terms:**

- **Attribution**: appropriate credit is required
- **Academic/research use**: permitted under the license terms
- **Commercial use**: not permitted under CC BY-NC 4.0 without separate permission

For the full license text, see [LICENSE](LICENSE) or visit:
https://creativecommons.org/licenses/by-nc/4.0/

Public third-party datasets retain their original licenses and terms. The currently registered 10x Genomics example datasets are identified as CC BY 4.0 in `datasets.yaml`.

## Citation

If you use SpeF-Phixer in your research, please cite the corresponding manuscript/software release as appropriate.

```bibtex
@software{spef_phixer,
  title={SpeF-Phixer: Spatially-extended Flow Phixer for spatially resolved directional gene-dependency inference},
  author={Toru Nagasaka},
  year={2026},
  version={1.2.2},
  url={https://github.com/nagasakatoru/spef-phixer-jupyter}
}
```
