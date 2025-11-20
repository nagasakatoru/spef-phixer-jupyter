# SpeF-Phixer: Downstream Pipeline for Spatial Causal Gene Triplet Analysis

Spatially-extended Phixer (SpeF-Phixer) is a downstream causal inference pipeline  
for integrating **precomputed AI-derived cellular maps** with **scRNA-seq expression
banks**. Given an existing table of detected cells (coordinates, AI classification,
and marker status), SpeF-Phixer performs:

1. Mapping of scRNA-seq expression profiles to detected cells  
2. Bootstrap φ-mixing inference  
3. Consensus causal triplet extraction  
4. GAM-based mediation / convergence assessment  
5. Real vs Null PDR (Path Density Ratio) computation  
6. Overlay visualization for mediated / converged triplets  

> **Note:**  
> This repository *does not perform AI cell detection or classification*.  
> All AI-derived cellular maps (e.g., `annotation.csv`) must be prepared beforehand.

---

## Features

- φ-mixing–based directed dependency estimation  
- Bootstrap stability assessment for edge and triplet consensus  
- GAM (Generalized Additive Models) for mediated / converged motif detection  
- Real vs Null PDR calculation  
- Minimal, clean, and reproducible pipeline suitable for academic publications  

---

## Installation

```bash
pip install -r requirements.txt
```

Requires **Python 3.10+**.

---

## Configuration

All settings are controlled via:

```
config/config_example.yaml
```

You can specify:

- paths to annotation CSV and scRNA-seq bank  
- bootstrap parameters  
- GAM settings  
- overlay generation options  

---

## Running the Pipeline

After editing the config file, run:

```bash
python -m spef_phixer.pipeline --config config/config_example.yaml
```

Optionally, an example notebook is provided:

```
notebooks/spef_phixer_demo.ipynb
```

---

## Repository Structure

```
spef-phixer-jupyter/
    config/
    spef_phixer/
    notebooks/
    data/
    output/
```

---

## License

This project is released under the  
**Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

You may use, modify, and share the code for **research and academic purposes**.  
**Commercial use is prohibited**.

See the full license in `LICENSE`.

---

## Citation

A citation will be added once the associated manuscript is published.
