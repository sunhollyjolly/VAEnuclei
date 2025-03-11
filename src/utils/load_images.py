#!/usr/bin/env python3
"""
load_images.py

Recursively scans all subfolders starting at a given root folder for files with 
extensions (e.g. .tif, .nd2), loads each file, and stacks them into a single 4D 
NumPy array of shape (N, C, X, Y), where N is the number of files.
- For single-channel images, the result will have shape (N, 1, X, Y).
- For multi-channel images, the result will have shape (N, C, X, Y).

Usage:
    data_4d = load_images_as_4d(root_folder, extensions=('.tif', '.nd2'), expected_channels=4, recursive=True)
"""

import os
import glob
import numpy as np
import tifffile

# Only if you plan to handle ND2 files:
try:
    from nd2reader import ND2Reader
except ImportError:
    ND2Reader = None


def load_images_as_4d(root_folder, 
                      extensions=('.tif', '.nd2'), 
                      expected_channels=None, 
                      recursive=True):
    """
    Recursively scan all subfolders starting at 'root_folder' for files with 
    given extensions (e.g. .tif, .nd2). Load each file and stack them into a 
    single 4D NumPy array: (N, C, X, Y) where N is the number of files.

    Args:
        root_folder (str): top-level directory to search.
        extensions (tuple): file extensions to look for.
        expected_channels (int or None): if provided, checks that each file has the expected number of channels.
        recursive (bool): whether to scan subfolders (True) or just the top-level (False).

    Returns:
        data_4d (np.ndarray): Array with shape (N, C, X, Y).
    """
    # 1) Gather all files with the given extensions
    if recursive:
        pattern = os.path.join(root_folder, '**')
    else:
        pattern = os.path.join(root_folder, '*')
    all_files = [
        f for f in glob.glob(pattern, recursive=recursive)
        if os.path.isfile(f) and f.lower().endswith(extensions)
    ]

    if not all_files:
        raise ValueError(f"No files with extensions {extensions} found in {root_folder}")

    # 2) Sort them to have a consistent ordering
    all_files = sorted(all_files)

    # 3) Inspect the first file to see how we'll interpret its shape
    first_file = all_files[0]
    first_arr, single_channel = read_image_as_3d(first_file, expected_channels)
    # first_arr: shape (C, X, Y) if multi-channel, or (1, X, Y) if single-channel

    # 4) Loop through the remaining files and load each image
    arr_list = [first_arr]
    for f in all_files[1:]:
        arr, sc_flag = read_image_as_3d(f, expected_channels)
        if sc_flag != single_channel:
            raise ValueError("Mismatch in single-channel vs multi-channel across files.")
        if arr.shape[0] != first_arr.shape[0]:
            raise ValueError(f"Mismatch in number of channels. {f} has shape {arr.shape}, expected {first_arr.shape}.")
        if arr.shape[1:] != first_arr.shape[1:]:
            raise ValueError(f"Mismatch in X,Y size. {f} has shape {arr.shape}, expected {first_arr.shape}.")
        arr_list.append(arr)

    # 5) Stack all images along a new axis -> shape (N, C, X, Y)
    data_4d = np.stack(arr_list, axis=0)
    print(f"Loaded {len(all_files)} files into shape {data_4d.shape}")
    return data_4d


def read_image_as_3d(filepath, expected_channels=None):
    """
    Read a single .tif or .nd2 file and return an array along with a flag 
    indicating if the image is effectively single-channel.
    
    For TIFF:
      - 2D images (X, Y) are reshaped to (1, X, Y).
      - 3D images are interpreted as either (C, X, Y) or (Z, X, Y) based on expected_channels.
      - 4D images are assumed to be in the shape (Z, C, X, Y) and are returned as is.
    
    Args:
        filepath (str): Path to the image file.
        expected_channels (int or None): Expected number of channels.
        
    Returns:
        tuple: (arr, single_channel) where:
          - arr is a NumPy array with shape (C, X, Y) for 2D/3D images, or remains (Z, C, X, Y) for 4D images.
          - single_channel is a boolean indicating whether the image is single-channel.
    """
    import os
    import tifffile
    file_ext = os.path.splitext(filepath)[1].lower()

    if file_ext == '.tif':
        arr = tifffile.imread(filepath)
        if arr.ndim == 2:
            # Single-channel 2D → reshape to (1, X, Y)
            arr = arr[np.newaxis, ...]
            single_channel = True
        elif arr.ndim == 3:
            # Could be (C, X, Y) or (Z, X, Y).
            if expected_channels is not None and arr.shape[0] == expected_channels:
                # Interpret as (C, X, Y)
                single_channel = (expected_channels == 1)
            else:
                # Interpret as (Z, X, Y) single-channel
                single_channel = (arr.shape[0] == 1)
            arr = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2])
        elif arr.ndim == 4:
            # Assume shape is (Z, C, X, Y)
            if expected_channels is not None and arr.shape[1] != expected_channels:
                raise ValueError(f"Expected {expected_channels} channels but got {arr.shape[1]} in {filepath}.")
            # For a 4D file, we leave it as is.
            single_channel = False
        else:
            raise ValueError(f"Unsupported TIFF shape {arr.shape} in {filepath}")
    elif file_ext == '.nd2':
        from nd2reader import ND2Reader
        with ND2Reader(filepath) as nd2:
            nd2.bundle_axes = 'zcyx'
            nd2.iter_axes = 't'
            stack = np.array(nd2)
            if stack.ndim == 3:
                if expected_channels is not None and stack.shape[0] == expected_channels:
                    single_channel = (expected_channels == 1)
                    arr = stack
                else:
                    single_channel = (stack.shape[0] == 1)
                    arr = stack
            elif stack.ndim == 4:
                Z, C, Xdim, Ydim = stack.shape
                if expected_channels is not None and C != expected_channels:
                    raise ValueError(f"Expected {expected_channels} channels but got {C} in {filepath}.")
                arr = stack
                single_channel = False
            else:
                raise ValueError(f"Unsupported ND2 shape {stack.shape} in {filepath}")
    else:
        raise ValueError(f"Unsupported file extension: {file_ext}")

    return arr, single_channel

