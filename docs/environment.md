# Environments

Segmentation and research notebooks have different dependencies. A single universal environment has not been validated for this repository.

## Existing PSI segmentation environment

The package metadata below was read on 2026-12-09 from `/home/kim_s2/miniforge3/envs/vaenuclei`, which uses Python 3.10.18:

| Package | Installed version |
| --- | --- |
| NumPy | 1.26.4 |
| pandas | 2.3.1 |
| SciPy | 1.15.2 |
| scikit-image | 0.20.0 |
| tifffile | 2023.8.12 |
| StarDist | 0.9.1 |
| TensorFlow | 2.19.1 |
| CSBDeep | 0.8.2 |
| nd2 | 0.10.3 |
| NMCO (`nmco`) | 0.1 |
| Matplotlib | 3.8.4 |
| scikit-learn | 1.7.2 |

[`requirements-segmentation.txt`](../requirements-segmentation.txt) records these direct dependencies as a starting point for a Python 3.10 installation:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-segmentation.txt
```

This is an observed version list, not a complete lockfile. A fresh dependency resolution, platform-specific TensorFlow support, and GPU setup have not been validated. The original [`vaenuclei_env.yml`](../vaenuclei_env.yml) is preserved for provenance; it is an older Linux Conda export, contains a machine-specific prefix, and differs from the observed environment above.

There is also a Python 3.9 environment under `/home/kim_s2/anaconda3/envs/vaenuclei`; it is distinct from the Python 3.10 environment above. The progress-check shell script still refers to that older path by default. Review its settings before use.

## Analysis and representation learning

Inspect the imports in the notebook you intend to run. Depending on the analysis, additional packages include:

- PyTorch and torchvision for learned representations and 3D models.
- LightGBM, UMAP, seaborn, and imbalanced-learn for selected analysis notebooks.
- Scanpy, AnnData, scprep, PHATE, MELD, igraph, and leidenalg for selected exploratory workflows.
- JupyterLab or another notebook frontend and a kernel registered to the chosen environment.
- Fiji/ImageJ with the required plugins for the `.ijm` macros.

These packages are not all installed in the observed PSI segmentation environment. Keep model-training and analysis dependencies separate when their version requirements conflict. No training checkpoints or external data downloads are initiated by the repository preparation.
