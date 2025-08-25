# segmentation.py — simple, production-ready QC + debug bundle
# -----------------------------------------------------------------------------
# What this provides (aligned with our latest plan):
# - 2D StarDist segmentation per slice
# - 3D unification via IoU "brushfire" (pivot near the middle slice)
# - Simple QC gates:
#     * 2D AREA gate on the middle slice (min/max)    [in px² or µm² via pixel_size_um]
#     * 3D gates on unified labels that TOUCH MIDDLE: [Z-min (optional Z-max), voxel volume min/max]
# - Always saves a per-slide DEBUG FOLDER:
#     * overlay.png (filled, color-coded: kept / fail-Z / fail-vol / 2D-small / 2D-large)
#     * hist_area.png, hist_vox.png (if any touch-middle)
#     * summary.json (counts)
# - If debug=True: also renders the plots inline and prints a short diagnosis report.
# - Per-cell 3D substack extraction for VAE input with per-channel masks:
#     * Epigenetic markers default to dilation=0
#     * Surface markers can be expanded via user arguments (per_channel_expansion)
#     * Donut masks only if per_channel_ring[name] == True
# -----------------------------------------------------------------------------

from __future__ import annotations
import os, json, logging
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
# top of file
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
from tifffile import imsave
from skimage.filters import gaussian, threshold_multiotsu
from skimage.segmentation import clear_border, expand_labels
from skimage.measure import regionprops_table, regionprops
from skimage.filters import threshold_otsu                   
from skimage.morphology import binary_dilation, disk   
try:
    from stardist.models import StarDist2D
except Exception:  # make StarDist optional for import-time
    StarDist2D = object  # type: ignore

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# QC gates (user-tunable). Areas can be given in px² OR µm² (with pixel_size_um).
# -----------------------------------------------------------------------------
@dataclass
class QCGates:
    # 2D area on the middle slice
    area_min_px2: Optional[float] = 300.0
    area_max_px2: Optional[float] = 1700.0
    # Alternative (µm²): set these plus pixel_size_um; overrides *_px2 if provided
    area_min_um2: Optional[float] = None
    area_max_um2: Optional[float] = None
    pixel_size_um: Optional[float] = None  # XY pixel size in µm (assume square pixels)

    # 3D gates on unified labels that touch the middle slice
    z_min: int = 5                 # min #Z slices
    z_max: Optional[int] = None
    vox_min: int = 8000
    vox_max: Optional[int] = 30000

    # Unification threshold for IoU brushfire
    iou_link: float = 0.30

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QCGates":
        """Build QCGates from a plain dict (e.g., YAML/JSON)."""
        allowed = {k: d[k] for k in cls.__annotations__.keys() if k in d}
        return cls(**allowed)

    def area_bounds_px2(self) -> Tuple[float, float]:
        """Return (area_min, area_max) in px², converting from µm² if needed."""
        if self.area_min_um2 is not None or self.area_max_um2 is not None:
            if not self.pixel_size_um or self.pixel_size_um <= 0:
                raise ValueError("pixel_size_um must be provided to use *_um2 area gates.")
            px2_per_um2 = 1.0 / (self.pixel_size_um ** 2)
            a_min = self.area_min_um2 * px2_per_um2 if self.area_min_um2 is not None else 0.0
            a_max = self.area_max_um2 * px2_per_um2 if self.area_max_um2 is not None else float("inf")
            return float(a_min), float(a_max)
        a_min = 0.0 if self.area_min_px2 is None else float(self.area_min_px2)
        a_max = float("inf") if self.area_max_px2 is None else float(self.area_max_px2)
        return a_min, a_max


# -----------------------------------------------------------------------------
# StarDist helpers
# -----------------------------------------------------------------------------
def _preprocess_slice_for_stardist(img_slice: np.ndarray) -> np.ndarray:
    """Light denoise + simple foregrounding → robust [0,1] scaling."""
    img_smoothed = gaussian(img_slice, sigma=1)
    thr = threshold_multiotsu(img_smoothed, classes=3)
    foreground = img_smoothed > thr[0]
    img_pre = img_smoothed * foreground
    mi, ma = float(img_pre.min()), float(img_pre.max())
    return (img_pre - mi) / (ma - mi + 1e-8)


def segment2d(img_slice: np.ndarray,
              model: StarDist2D,
              blocksize: int = 1024) -> Tuple[np.ndarray, dict]:
    """Segment a 2D slice with StarDist and remove border-touching objects."""
    img_pre = _preprocess_slice_for_stardist(img_slice)
    if max(img_pre.shape) > 2000:
        try:
            labels, details = model.predict_instances_big(
                img_pre, axes="YX",
                block_size=blocksize, min_overlap=200, context=200,
                show_progress=False, labels_out_dtype=np.uint16
            )
        except Exception:
            labels, details = model.predict_instances(img_pre)
    else:
        labels, details = model.predict_instances(img_pre)

    labels = clear_border(labels, buffer_size=1)
    return labels.astype(np.uint32), details


# -----------------------------------------------------------------------------
# IoU brushfire: unify slice labels into a 3D label volume
# -----------------------------------------------------------------------------
def _choose_pivot_slice(label_stack: np.ndarray, search_radius: int = 3) -> int:
    """Pick slice (near middle) that contains the most objects."""
    Z = label_stack.shape[0]
    zmid = Z // 2
    z0, z1 = max(0, zmid - search_radius), min(Z, zmid + search_radius + 1)
    counts = [(z, np.unique(label_stack[z][label_stack[z] > 0]).size) for z in range(z0, z1)]
    if not counts:
        return zmid
    best_z, best_cnt = max(counts, key=lambda t: t[1])
    return best_z if best_cnt > 0 else zmid


def _pair_order_from_pivot(Z: int, z_pivot: int):
    """Yield (prev_z, curr_z) pairs as we propagate outwards from the pivot."""
    step = 1
    while True:
        made = False
        if z_pivot + step < Z:
            yield (z_pivot + step - 1, z_pivot + step); made = True
        if z_pivot - step >= 0:
            yield (z_pivot - step + 1, z_pivot - step); made = True
        if not made:
            break
        step += 1


def _relabel_by_iou(prev_lab: np.ndarray,
                    curr_lab: np.ndarray,
                    next_new_label: int,
                    iou_thr: float = 0.30,
                    allowed_prev_ids: Optional[set] = None,
                    no_new_cells: bool = False) -> Tuple[np.ndarray, int]:
    """
    Map current-slice labels to previous-slice labels using IoU.
    If allowed_prev_ids is provided, constrain matches to that set.
    If no_new_cells is True, unmatched labels are dropped (→ 0).
    """
    curr_ids = np.unique(curr_lab); curr_ids = curr_ids[curr_ids > 0]
    if curr_ids.size == 0:
        return curr_lab, next_new_label

    pmax = int(prev_lab.max()); cmax = int(curr_lab.max()); base = cmax + 1
    mask = (prev_lab > 0) & (curr_lab > 0)
    out = curr_lab.copy()

    if mask.any():
        keys = prev_lab[mask].astype(np.int64) * base + curr_lab[mask].astype(np.int64)
        inter = np.bincount(keys, minlength=(pmax + 1) * (cmax + 1)).reshape(pmax + 1, cmax + 1)
        inter[0, :] = 0; inter[:, 0] = 0

        if allowed_prev_ids is not None:
            allowed = np.zeros(pmax + 1, dtype=bool)
            for a in allowed_prev_ids:
                if 0 <= int(a) <= pmax:
                    allowed[int(a)] = True
            inter[~allowed, :] = 0

        prev_area = np.bincount(prev_lab[prev_lab > 0], minlength=pmax + 1)
        curr_area = np.bincount(curr_lab[curr_lab > 0], minlength=cmax + 1)

        for j in curr_ids:
            col = inter[:, j]
            if col.sum() == 0:
                if no_new_cells:
                    out[curr_lab == j] = 0
                else:
                    next_new_label += 1
                    out[curr_lab == j] = next_new_label
                continue
            i = int(np.argmax(col))
            iou = col[i] / (prev_area[i] + curr_area[j] - col[i] + 1e-8)
            if iou >= iou_thr:
                out[curr_lab == j] = i
            else:
                if no_new_cells:
                    out[curr_lab == j] = 0
                else:
                    next_new_label += 1
                    out[curr_lab == j] = next_new_label
    else:
        if no_new_cells:
            out[out > 0] = 0
        else:
            for j in curr_ids:
                next_new_label += 1
                out[curr_lab == j] = next_new_label

    return out, next_new_label


def brushfire_combine_stacks(label_stack: np.ndarray,
                             pivot: str | int = "auto",
                             iou_thr: float = 0.30,
                             no_new_cells: bool = False) -> np.ndarray:
    """Unify 2D slice labels (Z, Y, X) into a 3D label volume."""
    assert label_stack.ndim == 3, "label_stack must be (Z, Y, X)."
    Z = label_stack.shape[0]
    if isinstance(pivot, int):
        z_pivot = int(np.clip(pivot, 0, Z - 1))
    elif pivot == "middle":
        z_pivot = Z // 2
    else:
        z_pivot = _choose_pivot_slice(label_stack, search_radius=3)

    relabeled = np.zeros_like(label_stack, dtype=np.int32)
    relabeled[z_pivot] = label_stack[z_pivot]
    next_new_label = int(relabeled[z_pivot].max())

    for prev_z, curr_z in _pair_order_from_pivot(Z, z_pivot):
        prev = relabeled[prev_z]; curr = label_stack[curr_z]
        allowed_prev = set(np.unique(prev)) - {0} if no_new_cells else None
        new_curr, next_new_label = _relabel_by_iou(prev, curr, next_new_label,
                                                   iou_thr=iou_thr,
                                                   allowed_prev_ids=allowed_prev,
                                                   no_new_cells=no_new_cells)
        relabeled[curr_z] = new_curr

    # compact to 1..N
    u = np.unique(relabeled); u = u[u > 0]
    if u.size:
        lut = np.zeros(int(u.max()) + 1, dtype=np.int32)
        lut[u] = np.arange(1, u.size + 1, dtype=np.int32)
        relabeled = lut[relabeled]
    return relabeled.astype(np.uint32)


# -----------------------------------------------------------------------------
# Middle-slice QC + 3D gates (touch-middle only), with debug bundle
# -----------------------------------------------------------------------------
def middle_qc_and_3d_gates(nuc: np.ndarray,
                           sd_model: StarDist2D,
                           gates: QCGates,
                           debug_dir: str,
                           debug: bool = False,
                           blocksize: int = 1024) -> Tuple[np.ndarray, dict]:
    """
    Parameters
    ----------
    nuc : (Z, Y, X) nuclear volume
    sd_model : StarDist2D model
    gates : QCGates (area bounds, z/vox, iou)
    debug_dir : where to save overlay/histograms/summary.json (always saved)
    debug : if True, also show plots inline and print diagnosis

    Returns
    -------
    labels_keep3d : (Z, Y, X) uint32
        unified 3D labels with only kept objects retained
    summary : dict of counts
    """
    Z, Y, X = nuc.shape
    zmid = Z // 2
    os.makedirs(debug_dir, exist_ok=True)

    # 1) 2D segmentation for middle slice (for AREA QC + visualization)
    labels_mid, _ = segment2d(nuc[zmid], sd_model, blocksize=blocksize)
    props_mid = regionprops_table(labels_mid, properties=("label", "area"))
    lab_mid = np.asarray(props_mid["label"], int) if len(props_mid["label"]) else np.array([], int)
    area_mid = np.asarray(props_mid["area"], float) if len(props_mid["area"]) else np.array([], float)

    a_min, a_max = gates.area_bounds_px2()
    ids_small = lab_mid[area_mid < a_min] if area_mid.size else np.array([], int)
    ids_large = lab_mid[area_mid > a_max] if area_mid.size else np.array([], int)
    ids_keep2d = lab_mid[(area_mid >= a_min) & (area_mid <= a_max)] if area_mid.size else np.array([], int)

    # 2) Segment all slices and unify, then consider only labels touching middle
    labels_slices = np.zeros_like(nuc, dtype=np.uint32)
    for z in range(Z):
        lab2d, _ = segment2d(nuc[z], sd_model, blocksize=blocksize)
        labels_slices[z] = lab2d

    labels_3d = brushfire_combine_stacks(labels_slices, pivot="auto",
                                         iou_thr=gates.iou_link, no_new_cells=False)

    ids_touch_mid = np.unique(labels_3d[zmid]); ids_touch_mid = ids_touch_mid[ids_touch_mid > 0]

    # 3) 3D stats + gates
    def z_occupancy(L, i): return int(np.unique(np.where(L == i)[0]).size)
    def volume(L, i): return int((L == i).sum())

    zocc = {i: z_occupancy(labels_3d, i) for i in ids_touch_mid}
    vox = {i: volume(labels_3d, i) for i in ids_touch_mid}

    def z_ok(v):   return (v >= gates.z_min) and (gates.z_max is None or v <= gates.z_max)
    def vox_ok(v): return (v >= gates.vox_min) and (gates.vox_max is None or v <= gates.vox_max)

    ids_fail_z = np.array([i for i in ids_touch_mid if not z_ok(zocc[i])], int)
    ids_fail_vol = np.array([i for i in ids_touch_mid if not vox_ok(vox[i])], int)

    ids_keep3d = np.array(sorted(set(ids_touch_mid) - set(ids_fail_z) - set(ids_fail_vol)), int)

    # Reindex kept-only
    lut = np.zeros(int(labels_3d.max()) + 1, dtype=np.uint32)
    if ids_keep3d.size:
        lut[ids_keep3d] = np.arange(1, ids_keep3d.size + 1, dtype=np.uint32)
    labels_keep3d = lut[labels_3d]

    # 4) Debug bundle
    _save_debug_bundle(
        debug_dir=debug_dir, nuc=nuc, labels_mid=labels_mid,
        ids_small=ids_small, ids_large=ids_large, ids_keep2d=ids_keep2d,
        labels_3d=labels_3d, ids_touch_mid=ids_touch_mid,
        ids_fail_z=ids_fail_z, ids_fail_vol=ids_fail_vol, ids_keep3d=ids_keep3d,
        area_mid=area_mid, vox_dict=vox, zmid=zmid, gates=gates, debug=debug
    )

    touch_total = int(ids_touch_mid.size)
    keep3d_n = int(ids_keep3d.size)

    summary = dict(
        total_mid=int(lab_mid.size),
        keep2d=int(ids_keep2d.size),
        small=int(ids_small.size),
        large=int(ids_large.size),
        touch_mid=touch_total,            # new name
        total_touch_mid=touch_total,      # alias for compatibility
        failZ=int(ids_fail_z.size),
        failVol=int(ids_fail_vol.size),
        keep3d=keep3d_n,                  # new name
        keep3D=keep3d_n,                  # alias for compatibility
        area_min_px2=float(a_min),
        area_max_px2=float(a_max),
        z_min=int(gates.z_min),
        z_max=(None if gates.z_max is None else int(gates.z_max)),
        vox_min=int(gates.vox_min),
        vox_max=(None if gates.vox_max is None else int(gates.vox_max)),
        iou_link=float(gates.iou_link),
    )

    if debug:
        print("[QC] Middle-Z area gate: "
              f"total={summary['total_mid']} | keep2D={summary['keep2d']} | "
              f"small={summary['small']} | large={summary['large']}")
        print("[QC] 3D (touch-middle): "
              f"total={summary['touch_mid']} | keep3D={summary['keep3d']} | "
              f"failZ={summary['failZ']} | failVol={summary['failVol']}")
    return labels_keep3d, summary


def _save_debug_bundle(debug_dir: str,
                       nuc: np.ndarray,
                       labels_mid: np.ndarray,
                       ids_small: np.ndarray,
                       ids_large: np.ndarray,
                       ids_keep2d: np.ndarray,
                       labels_3d: np.ndarray,
                       ids_touch_mid: np.ndarray,
                       ids_fail_z: np.ndarray,
                       ids_fail_vol: np.ndarray,
                       ids_keep3d: np.ndarray,
                       area_mid: np.ndarray,
                       vox_dict: Dict[int, int],
                       zmid: int,
                       gates: QCGates,
                       debug: bool = False) -> None:
    os.makedirs(debug_dir, exist_ok=True)

    # Hist: 2D area
    plt.figure(figsize=(6.6, 4))
    if area_mid.size:
        plt.hist(area_mid, bins=30, edgecolor="black")
    a_min, a_max = gates.area_bounds_px2()
    plt.axvline(a_min, color="red", linestyle="--", label=f"min {a_min:.0f}")
    if np.isfinite(a_max):
        plt.axvline(a_max, color="red", linestyle="--", label=f"max {a_max:.0f}")
    plt.title("2D area distribution — middle slice")
    plt.xlabel("Area (px²)"); plt.ylabel("Count"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(debug_dir, "hist_area.png"))
    if debug: plt.show()
    plt.close()

    # Hist: 3D voxel volumes (only for touch-middle IDs)
    if ids_touch_mid.size:
        vols = np.array([vox_dict[i] for i in ids_touch_mid], int)
        plt.figure(figsize=(6.6, 4))
        plt.hist(vols, bins=30, edgecolor="black")
        plt.axvline(gates.vox_min, color="red", linestyle="--", label=f"min {gates.vox_min}")
        if gates.vox_max is not None:
            plt.axvline(gates.vox_max, color="red", linestyle="--", label=f"max {gates.vox_max}")
        plt.title("3D voxel volume distribution — touch middle")
        plt.xlabel("Voxels"); plt.ylabel("Count"); plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(debug_dir, "hist_vox.png"))
        if debug: plt.show()
        plt.close()

    # Filled, color-coded overlay on raw middle slice
    mid3d = labels_3d[zmid]
    CAT = np.zeros_like(mid3d, dtype=np.uint8)

    def _paint_ids_3d(ids: np.ndarray, code: int):
        if ids.size:
            CAT[np.isin(mid3d, ids)] = code

    # Priority: kept (1) > failZ (2) > failVol (3); then 2D context (4,5)
    _paint_ids_3d(ids_keep3d, 1)
    _paint_ids_3d(ids_fail_z, 2)
    _paint_ids_3d(ids_fail_vol, 3)
    CAT[np.isin(labels_mid, ids_small)] = 4
    CAT[np.isin(labels_mid, ids_large)] = 5

    cmap = ListedColormap([
        (0, 0, 0, 0.0),          # 0: none (transparent)
        (0.0, 1.0, 1.0, 0.55),   # 1: kept (cyan)
        (1.0, 0.0, 1.0, 0.55),   # 2: fail Zmin (magenta)
        (1.0, 1.0, 0.0, 0.55),   # 3: fail volume (yellow)
        (1.0, 0.55, 0.0, 0.55),  # 4: 2D small (orange)
        (0.5, 1.0, 0.0, 0.55),   # 5: 2D large (lime)
    ])

    plt.figure(figsize=(7.2, 7.2))
    plt.imshow(nuc[zmid], cmap="magma")
    plt.imshow(CAT, cmap=cmap, interpolation="none")
    plt.axis("off")
    handles = [
        mpatches.Patch(color=cmap.colors[1], label="kept"),
        mpatches.Patch(color=cmap.colors[2], label="fail Z"),
        mpatches.Patch(color=cmap.colors[3], label="fail vol"),
        mpatches.Patch(color=cmap.colors[4], label="2D small"),
        mpatches.Patch(color=cmap.colors[5], label="2D large"),
    ]
    plt.legend(handles=handles, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(debug_dir, "overlay.png"))
    if debug: plt.show()
    plt.close()

    # Summary JSON
    summary = {
        "keep2D": int(np.size(ids_keep2d)),
        "small": int(np.size(ids_small)),
        "large": int(np.size(ids_large)),
        "touch_mid": int(np.size(ids_touch_mid)),
        "total_touch_mid": int(np.size(ids_touch_mid)),  # alias
        "keep3D": int(np.size(ids_keep3d)),
        "keep3d": int(np.size(ids_keep3d)),              # alias
        "failZ": int(np.size(ids_fail_z)),
        "failVol": int(np.size(ids_fail_vol)),
        "area_min_px2": gates.area_bounds_px2()[0],
        "area_max_px2": gates.area_bounds_px2()[1],
        "z_min": gates.z_min,
        "z_max": gates.z_max,
        "vox_min": gates.vox_min,
        "vox_max": gates.vox_max,
        "iou_link": gates.iou_link,
    }
    with open(os.path.join(debug_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


# -----------------------------------------------------------------------------
# 3D per-cell extraction for VAE inputs
#   Epigenetic markers: expansion = 0 by default
#   Surface markers: pass per_channel_expansion[name] > 0 for solid expansion
#   Donut mask only if per_channel_ring[name] == True
# -----------------------------------------------------------------------------
def extract_cell_3d_substacks_with_markers(
    unified_stack: np.ndarray,                 # (Z, Y, X) labels (kept only)
    raw_multichannel: np.ndarray,              # (Z, C, Y, X)
    channel_mapping: Dict[str, int],           # {'nuclear': 0, 'H3K27AC':1, 'CD3':2, ...}
    expansion_radius: int = 0,                 # default dilation if not overridden per-channel
    per_channel_expansion: Optional[Dict[str, int]] = None,  # e.g. {'CD3': 12}
    per_channel_ring: Optional[Dict[str, bool]] = None,      # ignored (no donut)
    normalize_channels: bool = False,
    norm_percentiles: Tuple[float, float] = (1.0, 99.9),
    # NEW: CD3 post-processing controls (wired from pipeline)
    cd3_intensity_threshold: float = 1600.0,   # mean < thr -> blank
    nuclear_fill_dilate_px: int = 3,           # union Otsu with (dilated) DAPI mask
) -> List[dict]:
    """
    Builds a dict per cell containing 3D crops for nuclear + markers, with masks.
    For surface markers, the default is **solid expansion** (raw × expanded mask).
    Set per_channel_ring[name]=True only if you want a donut (expanded \ nuclear).
    """
    assert raw_multichannel.ndim == 4, "raw_multichannel must be (Z, C, Y, X)"
    Z, C, Y, X = raw_multichannel.shape
    per_channel_expansion = per_channel_expansion or {}
    per_channel_ring = per_channel_ring or {}

    cells: List[dict] = []
    labels = [int(l) for l in np.unique(unified_stack) if l > 0]

    def maybe_norm(vol: np.ndarray) -> np.ndarray:
        if not normalize_channels:
            return vol.astype(np.float32)
        lo, hi = np.percentile(vol, norm_percentiles[0]), np.percentile(vol, norm_percentiles[1])
        vol = np.clip(vol, lo, hi)
        return ((vol - lo) / (hi - lo + 1e-8)).astype(np.float32)

    for lab in labels:
        nuc_mask = (unified_stack == lab)  # (Z,Y,X) bool

        # Build per-marker masks and union bbox
        union_mask = nuc_mask.copy()
        marker_masks: Dict[str, np.ndarray] = {}

        for name, ch in channel_mapping.items():
            if name == 'nuclear':
                continue
            dist = int(per_channel_expansion.get(name, expansion_radius))
            ring = bool(per_channel_ring.get(name, False))

            # Solid expansion (default) using label topology; donut only if ring=True
            if dist > 0:
                expanded = expand_labels(unified_stack.astype(np.int32), distance=dist) == lab
            else:
                expanded = (unified_stack == lab)
            m_mask = expanded
            if per_channel_ring and any(per_channel_ring.values()):
                import warnings
                warnings.warn("per_channel_ring is ignored; donut masks are disabled (filled masks only).",
                            RuntimeWarning)

            marker_masks[name] = m_mask
            union_mask = np.logical_or(union_mask, m_mask)

        # bbox for all channels
        idx = np.argwhere(union_mask)
        if idx.size == 0:
            continue
        z0, y0, x0 = idx.min(axis=0)
        z1, y1, x1 = idx.max(axis=0) + 1

        # Assemble outputs
        cell = {
            'cell_id': lab,
            'bbox': (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)),  # (z0,z1,y0,y1,x0,x1)
            'nuclear_3d': None,
            'nuclear_mask_3d': None,
            'markers': {},
            'marker_masks_3d': {}
        }

        nuc_idx = int(channel_mapping['nuclear'])
        nuc_vol = raw_multichannel[:, nuc_idx]  # (Z, Y, X)
        cell['nuclear_mask_3d'] = nuc_mask[z0:z1, y0:y1, x0:x1].astype(np.uint8)
        cell['nuclear_3d'] = maybe_norm(nuc_vol[z0:z1, y0:y1, x0:x1] * cell['nuclear_mask_3d'])

        for name, ch in channel_mapping.items():
            if name == 'nuclear':
                continue

            name_l = str(name).lower()
            vol = raw_multichannel[:, int(ch)]
            crop = vol[z0:z1, y0:y1, x0:x1].astype(np.float32)             # (Zc, Yc, Xc)
            vic_mask = marker_masks[name][z0:z1, y0:y1, x0:x1].astype(bool)  # expanded vicinity

            if name_l == 'cd3':
                # --- CD3: hard mean-gate per plane + Otsu + DAPI-fill, constrained by vicinity ---
                Zc = crop.shape[0]
                out = np.zeros_like(crop, dtype=np.float32)
                nuc_local = cell['nuclear_mask_3d'].astype(bool)            # (Zc, Yc, Xc) within bbox

                # optional 2D dilation of nuclear mask
                if nuclear_fill_dilate_px > 0:
                    se = disk(int(nuclear_fill_dilate_px))
                else:
                    se = None

                for zz in range(Zc):
                    plane = crop[zz]
                    mean_val = float(plane.mean())
                    if mean_val < float(cd3_intensity_threshold):
                        # below background threshold → blank slice
                        continue

                    # binary Otsu on raw plane
                    thr = threshold_otsu(plane)
                    otsu_fg = plane > thr

                    # dilated DAPI fill (to soften inner hole)
                    if se is not None:
                        nuc_fill = binary_dilation(nuc_local[zz], footprint=se)
                    else:
                        nuc_fill = nuc_local[zz]

                    # final mask: (Otsu OR nuc_fill) constrained by vicinity expansion (no donut)
                    final_mask = (otsu_fg | nuc_fill) & vic_mask[zz]

                    out[zz] = plane * final_mask.astype(np.float32)

                cell['markers'][name] = maybe_norm(out)
                cell['marker_masks_3d'][name] = (out > 0).astype(np.uint8)  # effective mask of what was kept

            else:
                # default for non-CD3 markers: raw × expanded solid mask
                m = (crop * vic_mask.astype(np.float32))
                cell['markers'][name] = maybe_norm(m)
                cell['marker_masks_3d'][name] = vic_mask.astype(np.uint8)


                cells.append(cell)

    return cells


def extract_cell_features_with_markers(
    unified_stack: np.ndarray,              # (Z,Y,X) kept-only, reindexed 1..N
    raw_multichannel: np.ndarray,           # (Z,C,Y,X)
    channel_mapping: Dict[str, int],
    expansion_radius: int = 0,
    do_max_projection: bool = True,
    output_size: Optional[int] = None,
) -> List[dict]:
    """
    Simple filled‑ROI features per kept cell:
      • For each marker channel (non‑nuclear), compute mean intensity inside the
        (optionally expanded) nuclear mask. If do_max_projection=True, compute on
        2D MIP; otherwise compute 3D mean.
    Returns: List[{'cell_id': int, 'markers': {name: {'mean_intensity': float}}}]
    """
    assert unified_stack.ndim == 3 and raw_multichannel.ndim == 4
    labels = [int(l) for l in np.unique(unified_stack) if l > 0]
    results: List[dict] = []

    for lab in labels:
        nuc_mask3d = (unified_stack == lab)
        if expansion_radius > 0:
            expanded = expand_labels(unified_stack.astype(np.int32), distance=int(expansion_radius)) == lab
            roi_mask3d = expanded
        else:
            roi_mask3d = nuc_mask3d

        entry = {'cell_id': lab, 'markers': {}}

        for name, ch in channel_mapping.items():
            if name == 'nuclear':
                continue
            vol = raw_multichannel[:, int(ch)]

            if do_max_projection:
                roi2d = roi_mask3d.max(axis=0)
                img2d = vol.max(axis=0)
                vals = img2d[roi2d]
            else:
                vals = vol[roi_mask3d]

            mean_val = float(vals.mean()) if vals.size else 0.0
            entry['markers'][name] = {'mean_intensity': mean_val}

        results.append(entry)

    return results


# -----------------------------------------------------------------------------
# Saving helpers for per-cell outputs
# -----------------------------------------------------------------------------
def _pad_or_crop_2d(img: np.ndarray, output_size: int) -> np.ndarray:
    """Center-crop/pad to output_size×output_size (2D)."""
    h, w = img.shape
    out = np.zeros((output_size, output_size), dtype=img.dtype)
    # crop if bigger
    if h > output_size:
        top = (h - output_size) // 2
        img = img[top:top + output_size, :]
        h = output_size
    if w > output_size:
        left = (w - output_size) // 2
        img = img[:, left:left + output_size]
        w = output_size
    # paste centered
    top = (output_size - h) // 2
    left = (output_size - w) // 2
    out[top:top + h, left:left + w] = img
    return out


def save_cell_outputs_split(
    cell_3d_data: List[dict],
    raw_dir: str,
    mask_dir: str,
    output_size: int = 64,
    save_stacked_channels: bool = False,
    channel_order: Optional[List[str]] = None,
    save_only_nuclear_slices: bool = True,
) -> None:
    """
    Saves each kept cell as per-z planes for each channel. Masks saved separately.
    If save_stacked_channels=True, also writes C×H×W stacks (use channel_order).

    Tip:
      For surface markers with expanded masks, set save_only_nuclear_slices=False
      so slices that have marker signal but no nuclear pixels are also saved.
    """
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for cell in cell_3d_data:
        cid = int(cell['cell_id'])
        rdir = os.path.join(raw_dir, f"cell_{cid}")
        mdir = os.path.join(mask_dir, f"cell_{cid}")
        os.makedirs(rdir, exist_ok=True)
        os.makedirs(mdir, exist_ok=True)

        nuc = cell.get('nuclear_3d')
        nmask = cell.get('nuclear_mask_3d')
        Z = int(nuc.shape[0]) if nuc is not None else 0

        if save_stacked_channels and (channel_order is None):
            channel_order = ['nuclear'] + sorted(list(cell.get('markers', {}).keys()))

        for z in range(Z):
            if save_only_nuclear_slices and nmask is not None and not nmask[z].any():
                continue

            if nuc is not None:
                imsave(os.path.join(rdir, f"{cid}_nuclear_{z}.tif"),
                       _pad_or_crop_2d(nuc[z].astype(np.float32), output_size))

            for name, vol in cell.get('markers', {}).items():
                imsave(os.path.join(rdir, f"{cid}_{name}_{z}.tif"),
                       _pad_or_crop_2d(vol[z].astype(np.float32), output_size))

            if nmask is not None:
                nm = (_pad_or_crop_2d(nmask[z].astype(np.uint8), output_size) * 255).astype(np.uint8)
                imsave(os.path.join(mdir, f"{cid}_2D_nuclear_mask_{z}.tif"), nm)

            if save_stacked_channels:
                planes: List[np.ndarray] = []
                for ch_name in channel_order:
                    if ch_name == 'nuclear' and nuc is not None:
                        planes.append(_pad_or_crop_2d(nuc[z], output_size))
                    elif ch_name in cell.get('markers', {}):
                        planes.append(_pad_or_crop_2d(cell['markers'][ch_name][z], output_size))
                if planes:
                    stack = np.stack(planes, axis=0).astype(np.float32)  # (C, H, W)
                    imsave(os.path.join(rdir, f"{cid}_stack_{z}.tif"), stack)


# -----------------------------------------------------------------------------
# Convenience: 3D segmentation wrapper (strict=False allows new cells)
# -----------------------------------------------------------------------------
def segment_3d_volume(volume_3d: np.ndarray,
                      model: StarDist2D,
                      blocksize: int = 1024,
                      strict: bool = False,
                      iou_thr: float = 0.30) -> np.ndarray:
    Z = int(volume_3d.shape[0])
    seg_slices = np.zeros_like(volume_3d, dtype=np.uint32)
    for z in range(Z):
        seg, _ = segment2d(volume_3d[z], model, blocksize=blocksize)
        seg_slices[z] = seg
    return brushfire_combine_stacks(seg_slices, pivot="auto", iou_thr=iou_thr, no_new_cells=strict)