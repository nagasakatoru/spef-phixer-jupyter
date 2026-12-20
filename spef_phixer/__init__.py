"""
SpeF-Phixer: Spatially extended phi-mixing analysis for spatial gene inference
=============================================================================

SpeF-Phixer is a spatially extended phi-mixing framework for directional
gene-dependency and gene-triplet inference from spatially resolved expression
data.

The package supports two input workflows:

1. Direct spatial transcriptomics
   Measured expression values and spatial coordinates can be supplied directly
   to the SpeF-Phixer core. Native loaders and analysis utilities are included
   for 10x Genomics Xenium and Visium HD data. In this workflow, no
   WSI--scRNA-seq probabilistic expression reconstruction or cell densification
   is required.

2. WSI-based reconstructed spatial expression
   Spatial expression profiles reconstructed upstream from pathology-derived
   cell coordinates and sc/snRNA-seq reference profiles can be supplied to the
   same SpeF-Phixer inference core.

Main Components
---------------
- scrna.py:
    Core SpeF-Phixer inference engine, including spatial gene-field
    construction, directional phi-mixing analysis, bootstrap consensus,
    GAM-based triplet classification, and spatial visualization utilities.
- pipeline.py:
    High-level interface for the WSI-based analysis workflow.
- io_spatial.py:
    Platform-agnostic loaders for measured 10x Xenium and Visium HD data.
- patch_select.py:
    Proxy cell-type assignment, tumor--immune interface-patch selection,
    and conversion of measured spatial data to SpeF-Phixer input frames.
- real_data.py:
    Direct SpeF-Phixer analysis of measured Xenium or Visium HD expression
    and coordinates, bypassing upstream WSI--scRNA-seq reconstruction.
- download_data.py / datasets.yaml:
    Utilities and dataset definitions for supported public spatial
    transcriptomics examples.
- experiment_b.py, experiment_c.py, experiment_d.py:
    Additional validation and sensitivity analyses for mapping-related
    uncertainty, spatial/expression perturbations, and spatial-decay kernels.

Basic Usage
-----------
WSI-based workflow::

    from spef_phixer.pipeline import run_spef_phixer

    result = run_spef_phixer("config.yaml")
    consensus_triplets = result["triplets"]
    consensus_edges = result["edges"]

Direct measured spatial transcriptomics can be analyzed with the command-line
interface in ``spef_phixer.real_data``. For example::

    python -m spef_phixer.real_data \
        --path /path/to/xenium/outs \
        --out ./results/xenium_crc \
        --platform xenium \
        --top-n 8 \
        --B 200

For Visium HD, use ``--platform visium_hd`` and optionally specify the bin
size, for example ``--bin-um 8``.

Interpretation
--------------
SpeF-Phixer infers spatially contextualized directional dependencies and
higher-order gene-triplet structures. These should be interpreted as
hypothesis-generating candidate regulatory relationships rather than as
experimentally established molecular causality.

Version
-------
1.1.1
"""

from .pipeline import run_spef_phixer

__all__ = [
    "run_spef_phixer",
]

__version__ = "1.1.3"
