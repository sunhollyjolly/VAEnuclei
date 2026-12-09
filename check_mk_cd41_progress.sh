#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-/home/kim_s2/anaconda3/envs/vaenuclei/bin/python}

DATA_ROOT="/home/kim_s2/mnt/mgg_data/Kapil/Megakaryocytes"
RESULTS_ROOT="/home/kim_s2/Desktop/PSI/VAEnuclei/results/Kapil/Megakaryocytes_CD41"

"$PYTHON" - <<'PY'
from pathlib import Path
import os, glob
import pandas as pd
import numpy as np

DATA_ROOT = Path("/home/kim_s2/mnt/mgg_data/Kapil/Megakaryocytes")
RESULTS_ROOT = Path("/home/kim_s2/Desktop/PSI/VAEnuclei/results/Kapil/Megakaryocytes_CD41")

GROUPS = ("iPSC_MK_CD41", "Reprogram_CD41", "RP_MK_CD41")
IMAGE_EXTS = (".nd2", ".tif", ".tiff")

OUT_DIR = RESULTS_ROOT / "_resume_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def find_leaf_image_folders():
    folders = []
    for dirpath, dirnames, filenames in os.walk(DATA_ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith("_") and not d.startswith(".")]

        rel = Path(dirpath).relative_to(DATA_ROOT)
        if len(rel.parts) == 0:
            continue
        if rel.parts[0] not in GROUPS:
            continue

        has_images = any(fn.lower().endswith(IMAGE_EXTS) for fn in filenames)

        # Same logic as your notebook: only leaf folders.
        if has_images and len(dirnames) == 0:
            folders.append(Path(dirpath))

    return sorted(folders)

def complete_seg_dirs_under(slide_out):
    seg_dirs = sorted(slide_out.glob("**/segmentation"))
    good = []
    incomplete = []

    for sd in seg_dirs:
        final_tif = sd / "segmentation_final.tif"
        masks = sd / "cell_patches" / "masks"
        raw = sd / "cell_patches" / "raw_single_channel"

        if final_tif.exists() and masks.is_dir() and raw.is_dir():
            good.append(sd)
        else:
            incomplete.append(sd)

    return good, incomplete

def has_features(seg_dir):
    return (
        (seg_dir / "nuclear_features.csv").exists()
        and (seg_dir / "marker_labels.csv").exists()
    )

rows = []
all_todo_seg = []
all_todo_feat = []

leaf_folders = find_leaf_image_folders()

total_expected_images = 0
total_complete_seg_units = 0
total_complete_feat_units = 0

for folder in leaf_folders:
    rel = folder.relative_to(DATA_ROOT)
    slide_out = RESULTS_ROOT / rel

    image_files = sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])

    expected = len(image_files)
    total_expected_images += expected

    complete_seg_dirs, incomplete_seg_dirs = complete_seg_dirs_under(slide_out)

    # Conservative count: cap complete segmentation units by expected image count.
    seg_done_units = min(len(complete_seg_dirs), expected)
    feat_done_units = sum(1 for sd in complete_seg_dirs if has_features(sd))

    total_complete_seg_units += seg_done_units
    total_complete_feat_units += feat_done_units

    if seg_done_units < expected:
        all_todo_seg.append(str(folder))

    for sd in complete_seg_dirs:
        if not has_features(sd):
            all_todo_feat.append(str(sd))

    if seg_done_units == expected and feat_done_units == expected:
        status = "DONE_ALL"
    elif seg_done_units == expected:
        status = "SEG_DONE_FEATURE_PENDING"
    elif seg_done_units == 0:
        status = "SEG_NOT_STARTED_OR_NO_VALID_OUTPUT"
    else:
        status = "SEG_PARTIAL"

    rows.append({
        "group": rel.parts[0] if len(rel.parts) > 0 else None,
        "replicate": rel.parts[1] if len(rel.parts) > 1 else None,
        "acquisition": rel.parts[2] if len(rel.parts) > 2 else None,
        "relative_folder": str(rel),
        "data_dir": str(folder),
        "results_dir": str(slide_out),
        "expected_image_files": expected,
        "complete_segmentation_dirs": len(complete_seg_dirs),
        "incomplete_segmentation_dirs": len(incomplete_seg_dirs),
        "seg_done_units_capped": seg_done_units,
        "feature_done_units": feat_done_units,
        "status": status,
    })

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "progress_per_acquisition.csv", index=False)

with open(OUT_DIR / "todo_segmentation_acquisition_folders.txt", "w") as f:
    f.write("\n".join(all_todo_seg) + ("\n" if all_todo_seg else ""))

with open(OUT_DIR / "todo_feature_segmentation_dirs.txt", "w") as f:
    f.write("\n".join(all_todo_feat) + ("\n" if all_todo_feat else ""))

seg_pct = 100 * total_complete_seg_units / total_expected_images if total_expected_images else 0
feat_pct = 100 * total_complete_feat_units / total_expected_images if total_expected_images else 0

print("\n================ Megakaryocytes_CD41 progress ================")
print(f"DATA_ROOT    : {DATA_ROOT}")
print(f"RESULTS_ROOT : {RESULTS_ROOT}")
print(f"Leaf acquisition folders : {len(leaf_folders)}")
print(f"Expected image files     : {total_expected_images}")
print()
print(f"Segmentation complete    : {total_complete_seg_units}/{total_expected_images}  ({seg_pct:.2f}%)")
print(f"Feature extraction done  : {total_complete_feat_units}/{total_expected_images}  ({feat_pct:.2f}%)")
print()
print("Status counts:")
print(df["status"].value_counts(dropna=False).to_string())

print("\nWrote:")
print(f"  {OUT_DIR / 'progress_per_acquisition.csv'}")
print(f"  {OUT_DIR / 'todo_segmentation_acquisition_folders.txt'}")
print(f"  {OUT_DIR / 'todo_feature_segmentation_dirs.txt'}")

if all_todo_seg:
    print("\nFirst acquisition needing segmentation/resume:")
    print(" ", all_todo_seg[0])

if all_todo_feat:
    print("\nFirst segmentation folder needing feature extraction:")
    print(" ", all_todo_feat[0])
PY
