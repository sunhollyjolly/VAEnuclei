#!/usr/bin/env python3
"""
segmentation_pipeline.py

This module provides a complete pipeline for:
1. 3D segmentation of the nuclear channel using StarDist with preprocessing.
2. Unifying labels across slices (brushfire_combine_stacks).
3. Extracting per-cell ring patches from the full raw volume.
4. Optionally, a global ring approach (compute_ring_images + extract_patches_from_ring_images).

All functions are designed for multi-channel, multi-z data.
"""

import os
import numpy as np
import tifffile
from glob import glob
from typing import Tuple, List, Union
import matplotlib.pyplot as plt

from stardist.models import StarDist2D
from skimage.io import imread, imsave
from skimage import segmentation, measure, exposure
from skimage.morphology import disk, binary_dilation
from skimage.filters import threshold_otsu, threshold_multiotsu
from skimage.filters import gaussian

########################################
# 1) brushfire_combine#################
def brushfire_combine_stacks(image_stack: np.ndarray) -> np.ndarray:
    """
    Combine 2D label slices into a unified 3D label stack by matching labels in adjacent slices.
    """
    relabelled_stack = np.zeros_like(image_stack)
    max_label = 0
    unique_counts = [len(np.unique(image_stack[z])) for z in range(image_stack.shape[0])]
    if image_stack.shape[0] < 30:
        z_mid = int(0.5 * image_stack.shape[0])
    else:
        z_mid = np.argmax(unique_counts)
        if z_mid == 0:
            z_mid += 1

    relabelled_stack[z_mid] = image_stack[z_mid]
    max_label = np.max(image_stack[z_mid])
    pairslist = []
    for z in range(z_mid):
        ztop = z_mid + z + 1
        zbot = z_mid - z - 1
        if ztop < image_stack.shape[0]:
            pairslist.append((z_mid + z, ztop))
        if zbot >= 0:
            pairslist.append((z_mid - z, zbot))
    if z_mid < 0.5 * image_stack.shape[0]:
        for z in range(ztop, image_stack.shape[0] - 1):
            if z + 1 < image_stack.shape[0]:
                pairslist.append((z, z + 1))
    else:
        for z in range(zbot, 0, -1):
            if z - 1 >= 0:
                pairslist.append((z, z - 1))
    for prev, curr in pairslist:
        current_slice = image_stack[curr]
        previous_slice = relabelled_stack[prev]
        current_labels = np.unique(current_slice[current_slice > 0])
        for label in current_labels:
            mask = (current_slice == label)
            overlap_labels, counts = np.unique(previous_slice[mask], return_counts=True)
            valid_indices = overlap_labels > 0
            overlap_labels = overlap_labels[valid_indices]
            counts = counts[valid_indices]
            if len(overlap_labels) > 0:
                best_overlap_label = overlap_labels[np.argmax(counts)]
                relabelled_stack[curr][mask] = best_overlap_label
            else:
                max_label += 1
                relabelled_stack[curr][mask] = max_label
        unique_labels = np.unique(relabelled_stack)
        unique_labels = unique_labels[unique_labels > 0]
        label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels, start=1)}
        for old_label, new_label in label_mapping.items():
            relabelled_stack[relabelled_stack == old_label] = new_label
    final_unique_labels = np.unique(relabelled_stack)
    final_unique_labels = final_unique_labels[final_unique_labels > 0]
    print("unique labels", len(final_unique_labels))
    return relabelled_stack


########################################
# 2) segment2d with Preprocessing
########################################
def segment2d(img_slice: np.ndarray,
              model: StarDist2D,
              blocksize: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess and segment a 2D slice using StarDist.
    
    Preprocessing steps:
      - Gaussian smoothing (sigma=1).
      - Multi-Otsu thresholding (3 classes) to determine a foreground mask.
      - Multiply smoothed image by the foreground mask.
      - Normalize to [0,1] before segmentation.
    """
    # Apply Gaussian smoothing
    img_smoothed = gaussian(img_slice, sigma=1)
    # Use multi-Otsu to determine thresholds (3 classes)
    thresholds = threshold_multiotsu(img_smoothed, classes=3)
    # Use the lowest threshold to generate a foreground mask
    foreground = img_smoothed > thresholds[0]
    img_preprocessed = img_smoothed * foreground
    # Normalize to [0,1]
    img_preprocessed = (img_preprocessed - img_preprocessed.min()) / (img_preprocessed.max() - img_preprocessed.min() + 1e-8)
    
    if img_slice.shape[0]> 2000:
            labels, details = model.predict_instances_big(img_slice,axes='YX',
                                                        block_size=blocksize,
                                                        min_overlap=200,context=200,
                                                        show_progress=False,labels_out_dtype=np.uint16)
    else:
        labels, details = model.predict_instances(img_slice)
    labels = segmentation.clear_border(labels, buffer_size=1)
    return labels,labels


########################################
# 3) segment_3d_volume
########################################
def segment_3d_volume(volume_3d: np.ndarray,
                      model: StarDist2D,
                      blocksize: int = 1024) -> np.ndarray:
    """
    Segment each slice of a 3D nuclear channel using StarDist (with preprocessing),
    then combine the 2D labels across slices using brushfire_combine_stacks.
    """
    Z = volume_3d.shape[0]
    segmented_stack = np.zeros_like(volume_3d, dtype=np.uint16)
    for z in range(Z):
        slice_2d = volume_3d[z]
        seg_labels, _ = segment2d(slice_2d, model, blocksize=blocksize)
        segmented_stack[z] = seg_labels
    unified_stack = brushfire_combine_stacks(segmented_stack)
    return unified_stack


########################################
# 4) expand_mask
########################################
def expand_mask(binary_mask: np.ndarray, expansion_radius: int) -> np.ndarray:
    """
    Expand (dilate) a binary mask using a disk of radius expansion_radius.
    """
    # Import disk and binary_dilation locally to ensure they are defined.
    from skimage.morphology import disk, binary_dilation
    selem = disk(expansion_radius)
    expanded = binary_dilation(binary_mask, selem)
    return expanded


########################################
# 5) extract_cell_features_with_markers
########################################
def extract_cell_features_with_markers(
    unified_stack: np.ndarray,
    raw_multichannel: np.ndarray,
    channel_mapping: dict,
    output_size: int = 64,
    expansion_radius: int = 6,
    do_max_projection: bool = True
) -> list:
    """
    For each cell in the 3D unified segmentation, extract a bounding-box patch from the raw volume,
    then for marker channels, expand the nuclear mask (using expand_mask) and multiply to create a ring-like patch.
    Returns a list of dictionaries with keys: 'cell_id', 'nuclear_patch', and 'markers'.
    """
    def pad_or_crop_2d(img, out_size):
        h, w = img.shape
        pad_h_before = max((out_size - h) // 2, 0)
        pad_w_before = max((out_size - w) // 2, 0)
        padded = np.pad(img, ((pad_h_before, max(out_size - h - pad_h_before, 0)),
                              (pad_w_before, max(out_size - w - pad_w_before, 0))),
                        mode='constant', constant_values=0)
        return padded[:out_size, :out_size].astype(np.float32)

    cell_features = []
    labels = np.unique(unified_stack)
    labels = labels[labels > 0]
    for cell_id in labels:
        z_idx, x_idx, y_idx = np.where(unified_stack == cell_id)
        if len(z_idx) == 0:
            continue
        z_min, z_max = np.min(z_idx), np.max(z_idx)
        x_min, x_max = np.min(x_idx), np.max(x_idx)
        y_min, y_max = np.min(y_idx), np.max(y_idx)
        cell_seg_3d = (unified_stack[z_min:z_max+1, x_min:x_max+1, y_min:y_max+1] == cell_id).astype(np.uint8)
        cell_raw_4d = raw_multichannel[z_min:z_max+1, :, x_min:x_max+1, y_min:y_max+1]
        if do_max_projection:
            nuc_ch = channel_mapping['nuclear']
            nuc_patch_2d = np.max(cell_raw_4d[:, nuc_ch, :, :], axis=0)
            seg_patch_2d = (np.max(cell_seg_3d, axis=0) > 0).astype(np.uint8)
        else:
            z_mid = (z_min + z_max) // 2
            nuc_patch_2d = cell_raw_4d[z_mid, channel_mapping['nuclear'], :, :]
            seg_patch_2d = cell_seg_3d[z_mid]
        nuc_patch_fixed = pad_or_crop_2d(nuc_patch_2d, output_size)
        cell_dict = {
            'cell_id': int(cell_id),
            'nuclear_patch': nuc_patch_fixed,
            'markers': {}
        }
        expanded_mask = expand_mask(seg_patch_2d, expansion_radius)
        for marker_name, ch_idx in channel_mapping.items():
            if marker_name == 'nuclear':
                continue
            if do_max_projection:
                marker_2d = np.max(cell_raw_4d[:, ch_idx, :, :], axis=0)
            else:
                marker_2d = cell_raw_4d[z_mid, ch_idx, :, :]
            raw_marker_fixed = pad_or_crop_2d(marker_2d, output_size)
            ring_2d = marker_2d * expanded_mask
            ring_fixed = pad_or_crop_2d(ring_2d, output_size)
            if np.sum(expanded_mask) > 0:
                mean_intensity = float(np.mean(marker_2d[expanded_mask > 0]))
            else:
                mean_intensity = 0.0
            cell_dict['markers'][marker_name] = {
                'raw_patch': raw_marker_fixed,
                'ring_patch': ring_fixed,
                'mean_intensity': mean_intensity
            }
        cell_features.append(cell_dict)
    return cell_features


########################################
# 6) compute_ring_images (global ring approach)
########################################
def compute_ring_images(
    unified_stack: np.ndarray,
    raw_multichannel: np.ndarray,
    channel_mapping: dict,
    expansion_radius: int = 5
) -> np.ndarray:
    """
    For each z-slice, expand the nuclear mask (unified_stack[z] > 0) and multiply each marker channel.
    Returns a 4D array (Z, C, X, Y) of ring images. The nuclear channel is kept unchanged.
    """
    from skimage.morphology import disk, binary_dilation
    Z, C, X, Y = raw_multichannel.shape
    ring_images = np.zeros_like(raw_multichannel, dtype=raw_multichannel.dtype)
    for z in range(Z):
        label_mask_2d = (unified_stack[z] > 0).astype(np.uint8)
        expanded_mask = binary_dilation(label_mask_2d, disk(expansion_radius))
        for marker_name, ch_idx in channel_mapping.items():
            if marker_name == 'nuclear':
                ring_images[z, ch_idx] = raw_multichannel[z, ch_idx]
            else:
                ring_images[z, ch_idx] = raw_multichannel[z, ch_idx] * expanded_mask
    return ring_images


########################################
# 7) extract_patches_from_ring_images (global ring approach)
########################################
def extract_patches_from_ring_images(
    unified_stack: np.ndarray,
    ring_images: np.ndarray,
    output_size: int = 64
) -> list:
    """
    For each cell in unified_stack, extract a bounding-box patch from ring_images.
    Max-project the sub-volume along Z and pad/crop to (C, output_size, output_size).
    Returns a list of dictionaries with 'cell_id' and 'patch'.
    """
    def pad_or_crop_3d(img_3d, out_size):
        C, h, w = img_3d.shape
        new_h = max(h, out_size)
        new_w = max(w, out_size)
        padded = np.zeros((C, new_h, new_w), dtype=img_3d.dtype)
        offset_x = (new_h - h) // 2
        offset_y = (new_w - w) // 2
        padded[:, offset_x:offset_x+h, offset_y:offset_y+w] = img_3d
        final = padded[:, :out_size, :out_size]
        return final

    cell_patches = []
    labels = np.unique(unified_stack)
    labels = labels[labels > 0]
    for lbl in labels:
        z_idx, x_idx, y_idx = np.where(unified_stack == lbl)
        if len(z_idx) == 0:
            continue
        z_min, z_max = np.min(z_idx), np.max(z_idx)
        x_min, x_max = np.min(x_idx), np.max(x_idx)
        y_min, y_max = np.min(y_idx), np.max(y_idx)
        sub_vol = ring_images[z_min:z_max+1, :, x_min:x_max+1, y_min:y_max+1]
        sub_vol_2d = np.max(sub_vol, axis=0)  # (C, x_sub, y_sub)
        patch = pad_or_crop_3d(sub_vol_2d, output_size)
        cell_patches.append({
            'cell_id': int(lbl),
            'patch': patch
        })
    return cell_patches

########################################
# 8) Extracts a 3D sub-volume with markes
########################################

def extract_cell_3d_substacks_with_markers(
    unified_stack: np.ndarray,
    raw_multichannel: np.ndarray,
    channel_mapping: dict,
    expansion_radius: int = 6,
    do_ring: bool = True
) -> list:
    """
    For each cell in 'unified_stack', extract a bounding-box 3D sub-volume from
    'raw_multichannel'. If 'do_ring' is True, we apply a 2D dilation on each
    slice's nuclear mask to create a ring sub-volume for each marker.

    unified_stack: (Z, X, Y) final segmentation after QC.
    raw_multichannel: (Z, C, X, Y) raw data for all channels.
    channel_mapping: e.g. {'nuclear': 0, 'CD3': 1, 'CD25': 2}
    expansion_radius: how many pixels to dilate each slice's nuclear mask for the ring.
    do_ring: if True, we multiply each marker by the expanded nuclear mask per slice.

    Returns a list of dict, each dict representing one cell:
       {
         'cell_id': int,
         'zrange': (z_min, z_max),
         'markers': {
            marker_name: 3D NumPy array of shape (z_count, x_sub, y_sub),
            ...
         },
         'nuclear_3d': 3D array for the nuclear channel if you want it
       }
    """
    import numpy as np
    from skimage.morphology import disk, binary_dilation

    cell_3d_data = []
    labels = np.unique(unified_stack)
    labels = labels[labels > 0]

    for cell_id in labels:
        z_idx, x_idx, y_idx = np.where(unified_stack == cell_id)
        if len(z_idx) == 0:
            continue

        z_min, z_max = np.min(z_idx), np.max(z_idx)
        x_min, x_max = np.min(x_idx), np.max(x_idx)
        y_min, y_max = np.min(y_idx), np.max(y_idx)

        # 3D bounding box sub-stack
        cell_seg_3d = (unified_stack[z_min:z_max+1, x_min:x_max+1, y_min:y_max+1] == cell_id).astype(np.uint8)
        sub_volume = raw_multichannel[z_min:z_max+1, :, x_min:x_max+1, y_min:y_max+1]  # shape: (Z_range, C, x_sub, y_sub)

        # We'll store a dict for each marker
        cell_dict = {
            'cell_id': int(cell_id),
            'zrange': (z_min, z_max),
            'markers': {},
            # e.g. if we want the raw nuclear channel as well:
            'nuclear_3d': None
        }

        # Optionally store the nuclear sub-volume if you like
        nuc_ch = channel_mapping['nuclear']
        cell_dict['nuclear_3d'] = sub_volume[:, nuc_ch, :, :]  # shape (z_count, x_sub, y_sub)

        # For each marker (except 'nuclear'), we create a 3D array, slice by slice
        for marker_name, ch_idx in channel_mapping.items():
            if marker_name == 'nuclear':
                continue

            # shape: (z_count, x_sub, y_sub)
            marker_3d = sub_volume[:, ch_idx, :, :].copy()

            if do_ring:
                # For each z-slice in the bounding box, expand the nuclear seg patch in 2D
                # and multiply the marker by that ring mask
                ring_3d = np.zeros_like(marker_3d, dtype=marker_3d.dtype)
                selem = disk(expansion_radius)
                for zz in range(marker_3d.shape[0]):
                    slice_seg = cell_seg_3d[zz]  # shape (x_sub, y_sub)
                    # dilate
                    expanded = binary_dilation(slice_seg, selem)
                    ring_3d[zz] = marker_3d[zz] * expanded
                marker_3d = ring_3d  # use ring data

            cell_dict['markers'][marker_name] = marker_3d

        cell_3d_data.append(cell_dict)

    return cell_3d_data



########################################
# 9) Save 3D sub-volume into multiple 2D TIFF slices
########################################
def save_cell_3d_substacks(
    cell_3d_data: list,
    output_dir: str,
    save_as_3d_tiff: bool = False
):
    """
    Saves the 3D data returned by extract_cell_3d_substacks_with_markers.
    If save_as_3d_tiff=False, we save each z-slice as a separate 2D .tif:
        cell_1_CD3_z0.tif, cell_1_CD3_z1.tif, ...
    If save_as_3d_tiff=True, we save one 3D TIF stack: cell_1_CD3.tif with shape (Z, X, Y).

    cell_3d_data: list of dicts from extract_cell_3d_substacks_with_markers
    output_dir: where to put images
    """

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    for cell_dict in cell_3d_data:
        cell_id = cell_dict['cell_id']
        # Optionally, you could create a subfolder for each cell
        cell_folder = os.path.join(output_dir, f"cell_{cell_id}")
        os.makedirs(cell_folder, exist_ok=True)

        # Save nuclear 3D if you want:
        # If save_as_3d_tiff is True, we do a single volume
        if save_as_3d_tiff:
            nuc_3d_path = os.path.join(cell_folder, f"cell_{cell_id}_nuclear_3d.tif")
            tifffile.imwrite(nuc_3d_path, cell_dict['nuclear_3d'].astype(np.float32))
        else:
            # slice by slice
            for z in range(cell_dict['nuclear_3d'].shape[0]):
                slice_2d = cell_dict['nuclear_3d'][z]
                nuc_2d_path = os.path.join(cell_folder, f"cell_{cell_id}_nuclear_z{z}.tif")
                tifffile.imwrite(nuc_2d_path, slice_2d.astype(np.float32))

        # Save each marker
        for marker_name, vol_3d in cell_dict['markers'].items():
            if save_as_3d_tiff:
                # single 3D TIF for this marker
                marker_out = os.path.join(cell_folder, f"cell_{cell_id}_{marker_name}.tif")
                tifffile.imwrite(marker_out, vol_3d.astype(np.float32))
            else:
                # slice by slice
                for z in range(vol_3d.shape[0]):
                    marker_slice = vol_3d[z]
                    marker_2d_path = os.path.join(cell_folder, f"cell_{cell_id}_{marker_name}_z{z}.tif")
                    tifffile.imwrite(marker_2d_path, marker_slice.astype(np.float32))

