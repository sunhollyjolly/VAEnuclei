# VAEnuclei

**From multichannel microscopy to nuclear features and cell-state representations.**

VAEnuclei brings together a StarDist-based 3D nuclear segmentation pipeline, quality control, nuclear and chromatin feature extraction, and research notebooks for learned representations and donor-level analysis.

[Getting started](#getting-started) · [Workflow guide](docs/workflow.md) · [Notebook directory](docs/notebooks.md) · [Environment notes](docs/environment.md) · [Source provenance](docs/provenance.md)

## Workflow

```mermaid
flowchart LR
    A[TIFF / ND2 stacks] --> B[Slice-wise StarDist]
    B --> C[3D label linking and QC]
    C --> D[Per-cell crops and masks]
    D --> E[Nuclear and chromatin features]
    D --> F[VAE and 3D representation notebooks]
    E --> G[Donor-level analysis]
    F --> G
```

| Component | What it provides |
| --- | --- |
| Segmentation | Slice-wise nuclear detection, cross-Z label linking, middle-slice and volume gates, and contiguous-Z trimming |
| Feature extraction | Nuclear morphology, chromatin intensity and radial descriptors, marker measurements, and NMCO features when configured |
| Representation learning | CNN-VAE training and embedding code, plus exploratory 3D and population-state notebooks |
| Analysis | Donor-paired classification, radial-signal analysis, conditioned-media time-course analysis, and megakaryocyte workflows |

This is a research codebase with dataset-specific notebooks. The source is available here; microscopy data, generated feature tables, and trained checkpoints are managed separately on PSI. Notebook analyses and performance claims have not been independently rerun as part of this repository preparation.

## Getting started

### 1. Clone and select an environment

```bash
git clone https://github.com/sunhollyjolly/VAEnuclei.git
cd VAEnuclei
```

On PSI, use the existing Python 3.10 environment if available:

```bash
conda activate /home/kim_s2/miniforge3/envs/vaenuclei
```

For a new installation, start with Python 3.10 and the [dependency notes](docs/environment.md). The included environment files record existing environments; they are not a cross-platform installation guarantee.

### 2. Run segmentation

Run from the repository root and set the channel order to match your acquisition:

```bash
python examples/run_segmentation.py \
  --input /path/to/raw_images \
  --output /path/to/results \
  --channels '{"nuclear": 0, "H3K27Ac": 1, "CD3": 2}'
```

The example uses the pipeline's existing QC defaults. Tune area, Z-span, volume, and marker settings for your images before a full batch. Use `--gates examples/qc_gates.json` to supply explicit gates, and `--help` for available options. The default StarDist model is `2D_versatile_fluo`; the first use may download model weights.

For dataset-specific runs, begin with the notebooks under [`config/`](config), particularly [ex vivo](config/Duhita/ex_vivo_config.ipynb), [in vivo](config/Duhita/in_vivo_config.ipynb), or [megakaryocytes](config/Kapil/Megakaryocytes.ipynb). Review their path settings and file operations before executing cells.

### 3. Inspect outputs and continue analysis

Each input image receives a mirrored results directory:

```text
results/<relative-input-path>/<image-stem>/segmentation/
├── segmentation_final.tif
├── cell_features.csv
├── cell_patches/
│   ├── raw_single_channel/cell_*/
│   └── masks/cell_*/
├── nuclear_features.csv        # when feature extraction succeeds
├── marker_labels.csv           # when feature extraction succeeds
└── _debug/
```

Check the masks, `_debug` outputs, and log messages before interpreting features. The pipeline can continue after a feature-extraction warning, so the final segmentation file alone does not establish that feature extraction completed.

Use the [notebook directory](docs/notebooks.md) to choose the next analysis. Archived exploratory notebooks are identified separately from the current folder entry points.

## Repository layout

```text
config/                  Dataset-specific processing notebooks
src/segmentation/        Segmentation, QC, and batch orchestration
src/feature_extraction/  Chromatin features, VAE models, training helpers
src/data_anal/           Exploratory analysis
src/utils/               Image-loading utilities
notebooks/               QC and downstream analysis notebooks
examples/                Small command-line entry point and QC settings
docs/                    Workflow, environment, notebook index, provenance
data/                    Local input location (contents ignored)
results/                 Local output location (contents ignored)
```

## Reproducibility and scope

- Python sources and notebook cell contents from PSI are preserved. Saved notebook outputs and execution metadata are cleared for readable diffs and manageable repository size.
- Absolute paths in research notebooks describe the original PSI setup. Adapt them to your checkout and datasets; they are not bundled data locations.
- TIFF axis inference uses shape heuristics. Verify the loaded `(Z, C, Y, X)` shape, especially for short Z-stacks. ND2 loading selects the first value of non-image axes such as time or position.
- Features mix voxel/pixel quantities and intensity descriptors. Consult the implementation before interpreting physical units; setting `voxel_size` does not by itself calibrate every feature.
- See [provenance and validation](docs/provenance.md) for the scope of this source snapshot and the checks performed.

## Attribution and access

The repository retains contributor credits and attribution in the original source, including the ImageJ macros. No new software license is assigned by this cleanup. Repository access remains private; redistribution and reuse should follow the owners' permissions and the licenses of upstream dependencies.
