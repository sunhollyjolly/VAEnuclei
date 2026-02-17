This pipeline provides a **3D nuclear segmentation** workflow using **StarDist** on multi-channel, multi-Z data. It automatically:

1. Loads and normalizes each channel.  
2. Segments the nuclear channel (slice-by-slice) and unifies them in 3D.  
3. Removes single-slice artifacts, applies QC (voxel count & intensity thresholds).  
4. Extracts **2D ring-based** features for each cell.  
5. (Optional) Extracts **3D subvolumes** (bounding box) for each cell, either raw or ring-masked.  
6. Saves all results in a folder hierarchy mirroring your input structure.

---

## 1. Installation & Requirements

- **Python 3.10+**  
- [StarDist 2D](https://github.com/stardist/stardist)  
- [NumPy](https://numpy.org/), [tifffile](https://pypi.org/project/tifffile/), [scikit-image](https://scikit-image.org/)  
- [Matplotlib](https://matplotlib.org/) for optional visualization scripts.

Ensure these are installed in your environment:
```bash
pip install stardist tifffile scikit-image matplotlib
```

---

## 2. Usage

You typically call the pipeline with:
```python
from src.segmentation.seg_pipeline_main import run_segmentation_pipeline

run_segmentation_pipeline(
    folder_path="/path/to/input_tiffs",
    results_root="/path/to/output/results",
    model_path=None,
    channel_mapping={'nuclear': 0, 'CD3':1, 'CD25':2, 'CD69':3},
    min_voxels=300,
    max_voxels=20000,
    min_dapi_intensity=0.05,
    expansion_radius=6,
    do_max_projection=True,
    blocksize=1024,
    save_3d_subvolumes=True,
    ring_3d=True,
    save_3d_as_tiffstack=False,
    extensions=(".tif", ".nd2"),
    recursive=True
)
```

- **folder_path**: a directory containing `.tif`/`.nd2` files (multi-channel, multi-z).  
- **results_root**: root directory to mirror the input folder structure for output.  
- **model_path**: if `None`, uses built-in StarDist 2D model (“2D_versatile_fluo”). Otherwise, path to your custom model.  
- **channel_mapping**: dictionary with `'nuclear': <index>` plus any other marker channels.  
- **min_voxels, max_voxels**: size thresholds for removing small or huge objects.  
- **min_dapi_intensity**: remove objects below this nuclear intensity.  
- **expansion_radius**: for ring-based expansions around each nucleus, in pixels.  
- **do_max_projection**: if `True`, uses max-projection for the ring patch; otherwise, a single middle slice.  
- **blocksize**: for large images, used by `predict_instances_big`.  
- **save_3d_subvolumes**: if `True`, saves each cell’s bounding-box as multiple 2D slices or a 3D TIFF.  
- **ring_3d**: if `True`, multiplies each 2D slice by a dilated nuclear mask for each channel.  
- **save_3d_as_tiffstack**: if `True`, each marker is saved as one multi-page TIFF instead of separate slices.  
- **extensions**: file extensions to process.  
- **recursive**: if `True`, also process subdirectories of `folder_path`.

**Result**:  
- Final segmentations in `segmentation_final.tif`.  
- A `cell_features.csv` file with ring-based intensities.  
- An optional `cell_3d_subvolumes/` folder, containing 3D bounding boxes for each cell in each marker.

---

## 3. Pipeline Flow

Below is a simple diagram of the pipeline:

```
 ┌─────────────────────────────┐
 │   Multi-Channel TIF/ND2     │
 │ (Z, C, X, Y) from folder   │
 └──────────────┬──────────────┘
                │
        [Load & Normalize Channels]
                │
 ┌──────────────▼──────────────┐
 │  StarDist 2D (each Z-slice) │
 │   → brushfire unify in 3D   │
 └──────────────┬──────────────┘
                │
      [Remove single-slice labels,
       Filter by voxel count & intensity]
                │
 ┌──────────────▼──────────────┐
 │    2D ring-based feature    │
 │   extraction (max-proj or   │
 │      middle slice)          │
 └──────────────┬──────────────┘
                │
   [Optional] 3D bounding boxes
                │
 ┌──────────────▼──────────────┐
 │        Save output:         │
 │ - segmentation_final.tif    │
 │ - cell_features.csv         │
 │ - cell_3d_subvolumes/       │
 └──────────────────────────────┘
```

---

## 4. Output Structure

The pipeline preserves the **folder hierarchy** of your inputs. For example, if you run:
```
folder_path = "/data/raw/..."
results_root = "/results"
```
and inside `/data/raw` you have a subfolder `CD3CD25CD69/`, it will create `/results/CD3CD25CD69/...` subfolders. Each file `01.tif` becomes `results/CD3CD25CD69/01/segmentation_final.tif`, `cell_features.csv`, etc.

---

## 5. Visualization

### 5A) 2D Patches
Each cell has a **64×64** ring patch for nuclear + markers. You can either:
- **Load them** from the `cell_features` data structure, or
- Use a custom script to show them side by side with the mean intensity.

Example snippet:
```python
for cell_info in cell_features:
    cell_id = cell_info['cell_id']
    nuc_patch = cell_info['nuclear_patch']
    for marker_name, marker_dict in cell_info['markers'].items():
        ring_patch = marker_dict['ring_patch']
        mean_val = marker_dict['mean_intensity']
        # Show ring_patch in a plt subplot, etc.
```

### 5B) 3D Volumes
If `save_3d_subvolumes=True`, each cell is saved in `cell_3d_subvolumes/cell_{id}` as one `.tif` per z-slice or multi-page `.tif` if `save_3d_as_tiffstack=True`. You can load them in:

- **Napari** for a 3D view:
  ```python
  import napari
  import tifffile
  vol_3d = tifffile.imread("/results/.../cell_2_CD25.tif")  # shape (Z, X, Y)
  viewer = napari.Viewer()
  viewer.add_image(vol_3d, name="CD25 3D subvol")
  napari.run()
  ```
- or script your own 3D rendering.

---

## 6. Common Issues & Debugging

- **Invalid TIF** files (like `.DS_Store`) are skipped automatically. The pipeline logs an error and continues.  
- If you see an `ImportError` for `save_cell_3d_subvolumes` or similar, make sure your function names match between `segmentation.py` and `seg_pipeline_main.py`.  
- Large images might require `blocksize` tuning for `model.predict_instances_big`.  

---

## 7. Further Extensions

- Adjust QC criteria to incorporate marker intensities or shape metrics (`regionprops` from scikit-image).  
- Integrate interactive review using [Napari](https://napari.org/) or a web-based interface.  
- Expand ring size or measure sub-nuclear features by changing `expansion_radius`.  

---

## 8. Example Command

```python
from src.segmentation.seg_pipeline_main import run_segmentation_pipeline

run_segmentation_pipeline(
    folder_path="/home/kim_s2/Desktop/PSI/VAEnuclei/data/raw/reinforcement/Reinforcement_Breast_Cancer_tiff/CD3CD25CD69",
    results_root="/home/kim_s2/Desktop/PSI/VAEnuclei/results",
    model_path=None,  # or "/path/to/custom_stardist_model"
    channel_mapping={'nuclear': 0, 'CD3':1, 'CD25':2, 'CD69':3},
    min_voxels=300,
    max_voxels=20000,
    min_dapi_intensity=0.05,
    expansion_radius=6,
    do_max_projection=True,
    blocksize=1024,
    save_3d_subvolumes=True,
    ring_3d=True,
    save_3d_as_tiffstack=False,
    extensions=(".tif", ".nd2"),
    recursive=True
)
```
Check the console output for progress and any warnings. The final segmentation and extracted features appear under `results/`, preserving your input folder structure.

---

**Happy Segmentation!**
