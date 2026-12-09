# Workflow guide

## Segmentation entry point

`src.segmentation.seg_pipeline_main.run_segmentation_pipeline` scans an input directory recursively for TIFF and ND2 files. Provide `folder_path`, `results_root`, and a zero-based `channel_mapping` containing `nuclear`.

```python
from src.segmentation.seg_pipeline_main import run_segmentation_pipeline
from src.segmentation.segmentation import QCGates

run_segmentation_pipeline(
    folder_path="/path/to/raw_images",
    results_root="/path/to/results",
    channel_mapping={"nuclear": 0, "H3K27Ac": 1, "CD3": 2},
    gates=QCGates(area_min_px2=300, area_max_px2=1700,
                  z_min=4, vox_min=8000, vox_max=30000, iou_link=0.35),
    per_channel_expansion={"CD3": 10},
    output_size=64,
    debug=False,
)
```

These values illustrate the API, not a calibration for a new experiment. The pipeline performs middle-slice QC and 3D filtering, applies additional contiguous-Z checks, and saves per-cell crops. Review `segmentation.py` for the additional fixed intensity and Z-run settings. `per_channel_ring` is retained in the API, but the main pipeline's saved marker masks use filled expansion rather than an assumed donut-only ROI.

Keep the output directory outside the input directory so recursive input discovery cannot pick up generated TIFFs. Existing outputs may be overwritten on rerun.

## Feature extraction

The pipeline attempts Chromark-style extraction after segmentation. Its integrated settings are defined in `_run_chromark_features`; they are not all exposed as segmentation arguments. NMCO is enabled by default in `ChromarkParams` and must be importable when requested.

To run extraction separately with explicit parameters:

```python
from src.feature_extraction.chromark_feature_extraction import (
    ChromarkParams, run_chromark_extraction,
)

features, marker_labels = run_chromark_extraction(
    seg_dir="/path/to/results/sample/segmentation",
    params=ChromarkParams(surface_markers=("CD3",), use_nmco=True),
)
```

Setting `use_nmco=False` explicitly omits NMCO features. It produces a different feature set, so do not use it as a silent substitute for an NMCO-dependent downstream analysis. The current source exposes this Python API rather than the older standalone CLI described in some historical materials.

`cell_features.csv` contains simple filled-ROI marker intensities. `nuclear_features.csv` contains the richer nuclear, chromatin, and marker features; `marker_labels.csv` contains marker calls. Feature labels and segmentation IDs are local to each image. Preserve the image and donor metadata when merging tables.

## Representation learning and downstream analysis

The historical VAE notebook lives at `src/feature_extraction/Training_VAE_and_Embedding.ipynb`, alongside its local Python helpers. It requires separate training inputs and a PyTorch environment. Its working-directory assumptions and hardware settings must be reviewed before execution.

Current PSI analysis folders include donor-level classification, raw 3D models, radial feature analyses, and conditioned-media time courses. Their methods and results are defined in the notebooks; the repository landing page does not treat a notebook's narrative or saved conclusions as independently verified results. See the [notebook index](notebooks.md).

## Common setup issues

| Symptom | Check |
| --- | --- |
| `No module named src` | Start from the repository root or update the notebook bootstrap path. |
| NMCO import or extraction failure | Use the PSI environment with `nmco` installed; confirm `use_nmco` matches the intended feature set. |
| Empty or unexpectedly few cells | Inspect channel order, loaded axes, QC gates, fixed intensity thresholds, and `_debug` artifacts. |
| Segmentation exists but feature CSVs are absent | Read feature-extraction warnings; segmentation completion does not imply extraction completion. |
| Missing dataset or checkpoint | Data, models, and generated arrays remain external to this repository. |
| VAE or 3D notebook fails on CPU or GPU selection | Inspect its device settings; some historical model variants assume multiple CUDA devices. |

The older `src/segmentation/segmentation_pipeline.py`, if present, is retained from GitHub history. New batch examples use `seg_pipeline_main.py`.
