#!/usr/bin/env python3
"""
seg_pipeline_main.py — Middle-Z QC pipeline, save-only-passed

End-to-end nuclear-anchored segmentation for an entire folder.

Workflow
--------
1) Load .tif/.tiff/.nd2 as (Z, C, Y, X)
2) StarDist2D per-slice segmentation (nuclear) → unify across Z via IoU brushfire
3) Middle-slice 2D area gate + 3D gates on labels that touch the middle slice:
   - Z occupancy (min, optional max)
   - Voxel volume (min, optional max)
   - automatic removal of too-close doublets (nuclei nearly overlapping in 3D)
4) Save ONLY QC-passed cells:
   - kept-only label stack
   - per-cell 3D crops (nuclear + markers) with channel-aware masks
   - minimal features CSV
   - (integrated) Chromark feature extraction + robust surface marker calls

Debug artifacts (always saved; if debug=True also shown inline)
---------------------------------------------------------------
<...>/segmentation/_debug/
  - overlay.png, hist_area.png, hist_vox.png, summary.json

Outputs (per input file)
------------------------
<results_root>/<mirror_of_input>/segmentation/
  ├─ segmentation_final.tif               (KEPT labels only; (Z,Y,X), reindexed)
  ├─ cell_features.csv                    (filled-ROI 2D intensities; KEPT only)
  ├─ cell_patches/
  │   ├─ raw_single_channel/…             (per-Z planes: nuclear + markers)
  │   └─ masks/…                          (2D_nuclear_mask_* per Z)
  ├─ marker_labels.csv                    (from integrated Chromark extraction)
  └─ _debug/…                             (see above)
"""

from __future__ import annotations

import os
import glob
from pathlib import Path
from typing import Union, Dict, List, Optional

import numpy as np
import tifffile
from tifffile import TiffFileError
from stardist.models import StarDist2D

from src.segmentation.segmentation import (
    middle_qc_and_3d_gates,
    trim_labels_to_best_zrun,                
    extract_cell_3d_substacks_with_markers,
    extract_cell_features_with_markers,
    save_cell_outputs_split,
    QCGates,
)

# =============================================================================
# Feature-extraction integration helpers
# =============================================================================

def _detect_epigenetic_marker_from_seg(seg_root: str) -> str | None:
    """
    Inspect per-cell raw filenames to decide epigenetic marker.
    Returns 'H3K27Ac', 'H3K9me3', or None.

    Note: filenames come from `channel_mapping` keys used during saving.
    If you mislabel the epigenetic channel in `channel_mapping`, detection will
    reflect that name.
    """
    raw_root = Path(seg_root) / "cell_patches" / "raw_single_channel"
    if not raw_root.exists():
        return None
    k27 = k9 = 0
    # check a few cells for speed/robustness
    for d in sorted(raw_root.glob("cell_*"), key=lambda p: int(p.name.split("_")[-1]))[:5]:
        for f in d.glob("*.tif"):
            fn = f.name.lower()
            if "_h3k27ac_" in fn:
                k27 += 1
            elif "_h3k9me3_" in fn:
                k9 += 1
    if k27 == k9 == 0:
        return None
    return "H3K27Ac" if k27 >= k9 else "H3K9me3"


def _run_chromark_features(seg_root: str, qc_passed_count: int, channel_mapping: Dict[str, int]) -> None:
    """
    Run Chromark-style feature extraction for this segmentation folder.
    Skips automatically if no QC-passed cells.
    """
    if qc_passed_count <= 0:
        print("[INFO] No QC-passed cells → skipping Chromark feature extraction.")
        return

    try:
        from src.feature_extraction.chromark_feature_extraction import (
            run_chromark_extraction, ChromarkParams
        )
    except Exception as e:
        print(f"[WARN] Chromark import failed (skip FE) at {seg_root}: {e}")
        return

    epi = _detect_epigenetic_marker_from_seg(seg_root)

    # Surface markers MUST come from channel_mapping (exclude nuclear + known epi channels)
    _epi_names = {"h3k9me3", "h3k27ac"}
    surface_markers = tuple(
        k for k in channel_mapping.keys()
        if k.lower() not in ("nuclear", "dapi", "dna")
        and k.lower() not in _epi_names
    )

    if len(surface_markers) == 0:
        surface_markers = ("CD3",)  # last resort

    print(f"[INFO] {seg_root}: surface markers for Chromark = {surface_markers}")
    if epi is None:
        print(f"[WARN] {seg_root}: could not detect epigenetic marker; proceeding without epi features.")
    else:
        print(f"[INFO] {seg_root}: detected epigenetic marker → {epi}")

    FE_PARAMS = ChromarkParams(
        surface_markers=surface_markers,
        ring_px_2d=4,
        outer_ring_px_2d=6,
        ring_vox_3d=1,
        ring_for_rel=True,
        ring_border_max_frac=0.33,
        z_min_run_len=3,
        posterior_cut=0.40,
        enrichment_floor=0.03,
        coverage_frac_min=0.10,
        topk_for_fit=2,
        median_smooth_z=3,
        voxel_size=(0.5, 0.1625, 0.1625),
        use_log1p=True,
        rdp_bins=10,
        min_size_vox=200,
    )

    try:
        print(f"[RUN ] Chromark features → {seg_root}")
        feats_df, labels_df = run_chromark_extraction(
            seg_dir=seg_root,
            params=FE_PARAMS,
            drop_qc_failed=True,
        )
        print(f"[OK  ] {Path(seg_root)/'nuclear_features.csv'}  rows={len(feats_df)}")
        print(f"[OK  ] {Path(seg_root)/'marker_labels.csv'}    rows={len(labels_df)}")
    except Exception as e:
        print(f"[WARN] Chromark feature extraction failed for {seg_root}: {e}")


# =============================================================================
# I/O helpers
# =============================================================================

def replicate_folder_structure(input_root: str, file_path: str, output_root: str) -> str:
    """Mirror the input path under results_root (without file extension)."""
    rel_path = os.path.relpath(file_path, start=input_root)
    base_noext = os.path.splitext(rel_path)[0]
    return os.path.join(output_root, base_noext)


def _load_image_4d(path: str, expected_C: int) -> np.ndarray:
    """
    Load TIFF/ND2 and return array shaped (Z, C, Y, X).
    Drops non-image axes (T/S/R/V/P) by taking the first plane.
    Adds missing Z/C axes with length=1.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".tif", ".tiff"):
        arr = tifffile.imread(path)

        # Coerce to (Z,C,Y,X)
        if arr.ndim == 2:                       # (Y, X)
            arr = arr[np.newaxis, np.newaxis, ...]
        elif arr.ndim == 3:  # (Z,Y,X) or (C,Y,X)
            if expected_C is not None and arr.shape[0] == expected_C:
                # (C,Y,X)
                arr = arr[np.newaxis, ...]      # (1,C,Y,X)
            else:
                # (Z,Y,X)
                arr = np.expand_dims(arr, axis=1)  # (Z,1,Y,X)
        elif arr.ndim == 4:
            if arr.shape[-1] <= 8:              # (Z,Y,X,C)
                arr = np.moveaxis(arr, -1, 1)
            elif arr.shape[0] <= 8:             # (C,Z,Y,X)
                arr = np.moveaxis(arr, 0, 1)
            # else assume already (Z,C,Y,X)
        elif arr.ndim == 5:
            arr = arr[0]                        # drop T
            if arr.shape[-1] <= 8:
                arr = np.moveaxis(arr, -1, 1)
            elif arr.shape[0] <= 8:
                arr = np.moveaxis(arr, 0, 1)
        else:
            raise TiffFileError(f"Unsupported TIFF shape: {arr.shape}")

        if arr.ndim != 4:
            raise TiffFileError(f"Could not coerce to 4D (Z,C,Y,X). Got shape={arr.shape}")
        return arr.astype(np.float32)

    elif ext == ".nd2":
        try:
            from nd2 import ND2File
        except Exception as e:
            raise TiffFileError(f"ND2 support not available ({e}). Install `nd2<0.11`.") from e

        with ND2File(path) as nd:
            data = nd.asarray()  
            dims = tuple(d.upper() for d in nd.sizes.keys())

        # Drop non-image axes
        for ax in ("T", "S", "R", "V", "P"):
            if ax in dims:
                i = dims.index(ax)
                data = np.take(data, 0, axis=i)
                dims = tuple(d for d in dims if d != ax)

        # Ensure Z/C axes exist
        if "Z" not in dims:
            data = np.expand_dims(data, axis=0); dims = ("Z",) + dims
        if "C" not in dims:
            data = np.expand_dims(data, axis=-1); dims = dims + ("C",)

        try:
            z_ax = dims.index("Z"); c_ax = dims.index("C")
            y_ax = dims.index("Y"); x_ax = dims.index("X")
        except ValueError as e:
            raise TiffFileError(f"ND2 dims missing X/Y/Z/C (got dims={dims})") from e

        data = np.moveaxis(data, (z_ax, c_ax, y_ax, x_ax), (0, 1, 2, 3))
        return data.astype(np.float32)

    else:
        raise TiffFileError(f"Unsupported extension: {ext}")


# =============================================================================
# Pipeline
# =============================================================================

def run_segmentation_pipeline(
    folder_path: str,
    results_root: str,
    expansion_radius: int = 0,                   # global default for markers (epigenetics -> 0)
    output_size: Union[int, None] = 64,
    bbox_margin: int | None = None,              # reserved (API compatibility)
    model_path: str | None = None,
    channel_mapping: Dict[str, int] | None = None,
    # prediction/runtime
    blocksize: int = 1024,
    cd3_intensity_threshold: float = 1600.0,     # default used by mask-builder
    save_3d_as_tiffstack: bool = False,          # reserved; single planes preferred
    debug: bool = False,
    recursive: bool = True,
    extensions: tuple = ('.tif', '.tiff', '.nd2'),
    # QC tuning
    gates: Optional[QCGates] = None,             # user-provided QC gates
    normalize_channels: bool = False,
    save_stacked_channels: bool = False,
    save_only_nuclear_slices: bool = True,      # keep slices even if only expanded masks exist
    # Per-channel mask control (3D crops): override expansion by channel
    per_channel_expansion: Optional[Dict[str, int]] = None,   # e.g. {'CD3': 12}
    per_channel_ring: Optional[Dict[str, bool]] = None,       # ignored (no donut)
    # CD3 post-processing (fill the ring hole using DAPI)
    nuclear_fill_dilate_px: int = 3,             # union Otsu with DAPI mask dilated by N px
) -> None:
    """
    Scan `folder_path`, segment each file, and write outputs into `results_root`
    mirroring the input directory tree. Saves only QC-passed cells and a kept-only
    labels volume reindexed to 1..N.

    Notes
    -----
    • Epigenetic markers → keep default `expansion_radius=0`
    • Surface markers   → pass `per_channel_expansion={'CD3': <px>, ...}`
      For *non-donut* behavior (raw * expanded mask), set `per_channel_ring[name]=False`.
    """
    if channel_mapping is None or 'nuclear' not in channel_mapping:
        raise ValueError("channel_mapping must contain 'nuclear', e.g. {'nuclear':0,'H3K9me3':1,'CD3':2}")

    if not os.path.exists(folder_path):
        raise ValueError(f"Path does not exist: {folder_path}")

    os.makedirs(results_root, exist_ok=True)
    gates = gates or QCGates()  # defaults

    if debug:
        print("[DEBUG] Middle-Z QC pipeline enabled.")

    print(f"[INFO] Searching for files in: {folder_path}")
    pattern = os.path.join(folder_path, "**") if recursive else os.path.join(folder_path, "*")
    file_candidates = glob.glob(pattern, recursive=recursive)
    file_list = [f for f in file_candidates if os.path.isfile(f) and f.lower().endswith(extensions)]
    if not file_list:
        print(f"[WARNING] No files with extensions {extensions} found in {folder_path}")
        return
    file_list.sort()
    print(f"[INFO] Found {len(file_list)} file(s).")

    # Load StarDist2D model once
    try:
        if model_path is None:
            print("[INFO] Loading pretrained StarDist2D model: 2D_versatile_fluo")
            sd_model = StarDist2D.from_pretrained("2D_versatile_fluo")
        else:
            model_name = os.path.basename(os.path.normpath(model_path))
            base_dir   = os.path.dirname(os.path.normpath(model_path))
            print(f"[INFO] Loading custom StarDist2D model from {model_path}")
            sd_model = StarDist2D(None, name=model_name, basedir=base_dir)
        print("[INFO] StarDist2D model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to load StarDist2D model: {e}")
        return

    for fpath in file_list:
        out_dir = replicate_folder_structure(folder_path, fpath, results_root)
        print(f"\n[INFO] Processing file: {fpath}")
        print(f"      Results => {out_dir}")
        process_single_file(
            input_file=fpath,
            output_dir=out_dir,
            sd_model=sd_model,
            channel_mapping=channel_mapping,
            expansion_radius=expansion_radius,
            output_size=output_size,
            blocksize=blocksize,
            gates=gates,
            normalize_channels=normalize_channels,
            save_stacked_channels=save_stacked_channels,
            save_only_nuclear_slices=save_only_nuclear_slices,
            per_channel_expansion=per_channel_expansion,
            per_channel_ring=per_channel_ring,
            cd3_intensity_threshold=cd3_intensity_threshold,
            nuclear_fill_dilate_px=nuclear_fill_dilate_px,
            debug=debug,
        )
        print(f"[INFO] Done with {fpath}\n")

    print(f"[INFO] All files processed.")


def process_single_file(
    input_file: str,
    output_dir: str,
    sd_model: StarDist2D,
    channel_mapping: Dict[str, int],
    expansion_radius: Union[int, None],
    output_size: Union[int, None],
    blocksize: int,
    gates: QCGates,
    normalize_channels: bool,
    save_stacked_channels: bool,
    save_only_nuclear_slices: bool,
    per_channel_expansion: Optional[Dict[str, int]],
    per_channel_ring: Optional[Dict[str, bool]],
    cd3_intensity_threshold: float,
    nuclear_fill_dilate_px: int,
    debug: bool = False,
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    seg_root = os.path.join(output_dir, "segmentation")
    os.makedirs(seg_root, exist_ok=True)

    # ── Load ───────────────────────────────────────────────────────
    print(f"[INFO] Loading: {input_file}")
    try:
        raw_data = _load_image_4d(input_file, expected_C=len(channel_mapping))
    except TiffFileError as exc:
        print(f"[ERROR] Skipping file: {input_file}\n{exc}")
        return

    if raw_data.ndim != 4:
        print(f"[ERROR] Skipping file {input_file}. Expected 4D data, got {raw_data.shape}")
        return

    Z, C, Y, X = raw_data.shape
    print(f"[INFO] Final shape: (Z={Z}, C={C}, Y={Y}, X={X})")

    nuc_idx = int(channel_mapping['nuclear'])
    nuc_volume = raw_data[:, nuc_idx, :, :]   # (Z, Y, X)

    # ── QC + segmentation ─────────────────────────────────────────
    print("[INFO] Applying Middle-Z QC + 3D gates (touch-middle)…")
    kept_labels, qc_summary = middle_qc_and_3d_gates(
        nuc=nuc_volume,                 # (Z,Y,X)
        sd_model=sd_model,
        gates=gates,
        debug_dir=os.path.join(seg_root, "_debug"),
        debug=debug,
        blocksize=blocksize,
    )
    # ── Enforce per-cell best contiguous Z-run on the LABEL STACK itself ──
    if int(qc_summary.get("keep3d", 0)) > 0:
        kept_labels, ztrim_dbg = trim_labels_to_best_zrun(
            unified_stack=kept_labels,            # (Z,Y,X) kept-only labels
            raw_multichannel=raw_data,            # (Z,C,Y,X)
            channel_mapping=channel_mapping,      # must include "nuclear"
            return_debug=True,
        )
    else:
        ztrim_dbg = {"dropped_labels": []}

    # Optional: log how many labels survive after Z-run trimming
    qc_summary["keep3d_pre_ztrim"] = int(qc_summary.get("keep3d", 0))
    qc_summary["keep3d"] = int(np.unique(kept_labels)[np.unique(kept_labels) > 0].size)

    if debug:
        dropped = len(ztrim_dbg.get("dropped_labels", []))
        print(f"[QC] Z-run trim: dropped={dropped} | keep3D(after)={qc_summary['keep3d']}")

    if per_channel_ring and any(per_channel_ring.values()):
        print("[INFO] Donut rings are disabled here; using filled expanded masks for all markers.")

    # Save final kept-only label stack
    seg_path = os.path.join(seg_root, "segmentation_final.tif")
    tifffile.imwrite(seg_path, kept_labels.astype(np.uint32))
    print(f"[INFO] Final kept-only segmentation => {seg_path}")
    print(
    f"[INFO] Kept {qc_summary['keep3d']} cells "
    f"(touch-middle total={qc_summary['total_touch_mid']}, "
    f"failZ={qc_summary['failZ']}, "
    f"failVol={qc_summary['failVol']}, "
    f"failDoublet={qc_summary.get('failDoublet', 0)})"
)

    # ── Per-cell crops (3D) using channel-aware masks ─────────────
    print("[INFO] Building per-cell 3D crops (channel-aware masks)…")
    cells = extract_cell_3d_substacks_with_markers(
        unified_stack=kept_labels,                   # kept only (reindexed)
        raw_multichannel=raw_data,                   # (Z,C,Y,X)
        channel_mapping=channel_mapping,
        assume_labels_already_ztrimmed=False,
        expansion_radius=int(expansion_radius) if expansion_radius is not None else 0,
        per_channel_expansion=per_channel_expansion, # e.g. {'CD3': 12}
        per_channel_ring=per_channel_ring,           # ignored (no donut in saver)
        normalize_channels=normalize_channels,
        cd3_intensity_threshold=cd3_intensity_threshold,
        nuclear_fill_dilate_px=nuclear_fill_dilate_px,
    )

    # Save crops (per-Z planes); optional stacked channels if requested
    out_raw_dir  = os.path.join(seg_root, "cell_patches", "raw_single_channel")
    out_mask_dir = os.path.join(seg_root, "cell_patches", "masks")
    save_cell_outputs_split(
        cell_3d_data=cells,
        raw_dir=out_raw_dir,
        mask_dir=out_mask_dir,
        output_size=int(output_size) if output_size is not None else 64,
        save_stacked_channels=save_stacked_channels,
        channel_order=['nuclear'] + [k for k in channel_mapping.keys() if k != 'nuclear'],
        save_only_nuclear_slices=bool(save_only_nuclear_slices),
    )

    # ── Minimal features CSV (filled ROI means for kept labels) ───
    csv_path = os.path.join(seg_root, "cell_features.csv")
    cell_features_2d = extract_cell_features_with_markers(
        unified_stack=kept_labels,             # (Z,Y,X) kept-only (reindexed)
        raw_multichannel=raw_data,             # (Z,C,Y,X)
        channel_mapping=channel_mapping,
        per_channel_expansion=per_channel_expansion,
        expansion_radius=int(expansion_radius) if expansion_radius is not None else 0,
        do_max_projection=True,
        output_size=output_size,
    )
    markers = [k for k in channel_mapping if k != 'nuclear']
    with open(csv_path, 'w') as f:
        f.write(",".join(["cell_id"] + markers) + "\n")
        for cdict in cell_features_2d:
            row = [f"cell_{cdict['cell_id']}"] + [
                str(cdict['markers'].get(m, {}).get('mean_intensity', 0.0)) for m in markers
            ]
            f.write(",".join(row) + "\n")
    print(f"[INFO] Filled-ROI features => {csv_path}")

    # --- Integrated Chromark feature extraction (skip if no QC-passed cells) ---
    qc_passed = int(qc_summary.get("keep3d", 0))
    _run_chromark_features(seg_root=seg_root, qc_passed_count=qc_passed, channel_mapping=channel_mapping)