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
# -----------------------------------------------------------------------------

from __future__ import annotations
import os, json, logging
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
try:
    from tifffile import imwrite as imsave  # tifffile>=2021
except Exception:
    from tifffile import imsave  # older tifffile fallback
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
    z_min: int = 4             # min #Z slices
    z_max: Optional[int] = None
    vox_min: int = 8000
    vox_max: Optional[int] = 30000

    # Unification threshold for IoU brushfire
    iou_link: float = 0.35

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
    """Light denoise + simple foregrounding → robust [0,1] scaling.
    Robust to low-contrast / near-constant slices (multiotsu can fail).
    """
    img_smoothed = gaussian(img_slice, sigma=1, preserve_range=True)

    # Foregrounding: try multi-otsu, fallback to otsu, fallback to "all foreground"
    try:
        thr = threshold_multiotsu(img_smoothed, classes=3)
        foreground = img_smoothed > thr[0]
    except Exception:
        try:
            thr = threshold_otsu(img_smoothed)
            foreground = img_smoothed > thr
        except Exception:
            foreground = np.ones_like(img_smoothed, dtype=bool)

    img_pre = img_smoothed * foreground

    mi, ma = float(img_pre.min()), float(img_pre.max())
    if ma <= mi + 1e-12:
        # Avoid degenerate scaling (all zeros or constant)
        return np.zeros_like(img_pre, dtype=np.float32)

    return ((img_pre - mi) / (ma - mi + 1e-8)).astype(np.float32)



def segment2d(img_slice: np.ndarray,
              model: StarDist2D,
              blocksize: int = 1024) -> Tuple[np.ndarray, dict]:

    """Segment a 2D slice with StarDist and remove border-touching objects."""
    if not hasattr(model, "predict_instances"):
        raise ImportError(
            "StarDist2D is not available (stardist not installed) or model is invalid."
        )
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

def _centroid_yx_from_mask_2d(mask2d: np.ndarray) -> Tuple[int, int]:
    ys, xs = np.where(mask2d)
    if ys.size == 0:
        return -1, -1
    cy = int(np.round(ys.mean()))
    cx = int(np.round(xs.mean()))
    return cy, cx


def _crop_bounds_centered(cy: int, cx: int, output_size: int) -> Tuple[int, int, int, int]:
    half = output_size // 2
    y0 = cy - half
    x0 = cx - half
    y1 = y0 + output_size
    x1 = x0 + output_size
    return y0, y1, x0, x1


def _touches_border(mask2d: np.ndarray, margin: int = 0) -> bool:
    # mask2d is already in patch coordinates
    h, w = mask2d.shape
    if h == 0 or w == 0:
        return True
    m = int(max(0, margin))
    y0, y1 = 0 + m, h - 1 - m
    x0, x1 = 0 + m, w - 1 - m
    if y0 > y1 or x0 > x1:
        return True
    # any True in the forbidden border bands?
    if mask2d[: y0, :].any(): return True
    if mask2d[y1 + 1 :, :].any(): return True
    if mask2d[:, : x0].any(): return True
    if mask2d[:, x1 + 1 :].any(): return True
    return False
    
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
                             pivot: Union[str, int] = "auto",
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
                           blocksize: int = 1024,
                           enable_doublet_filter: bool = False,
                           doublet_dist_frac: float = 0.80) -> Tuple[np.ndarray, dict]:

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

    # Unify ONCE after all slices are segmented
    labels_3d = brushfire_combine_stacks(
        labels_slices, pivot="auto", iou_thr=gates.iou_link, no_new_cells=False
    )
    ids_touch_mid = np.unique(labels_3d[zmid])
    ids_touch_mid = ids_touch_mid[ids_touch_mid > 0]

    # --- MAP: middle-slice 2D labels (labels_mid) -> unified 3D IDs (labels_3d[zmid]) ---
    mid3d = labels_3d[zmid]


    def _map_2d_ids_to_3d(ids2d: np.ndarray) -> np.ndarray:
        mapped = []
        for j in ids2d:
            m = (labels_mid == int(j))
            if not m.any():
                continue
            v = mid3d[m]
            v = v[v > 0]
            if v.size == 0:
                continue
            # choose the 3D label with max overlap on the middle slice
            i = int(np.bincount(v).argmax())
            mapped.append(i)
        return np.array(sorted(set(mapped)), dtype=int)

    ids_fail_area_small_3d = _map_2d_ids_to_3d(ids_small)
    ids_fail_area_large_3d = _map_2d_ids_to_3d(ids_large)
    ids_pass_area_3d = _map_2d_ids_to_3d(ids_keep2d)

    # Any touch-middle 3D label that fails the 2D area gate should be dropped
    ids_fail_area_3d = np.array(
        sorted(set(ids_fail_area_small_3d) | set(ids_fail_area_large_3d)),
        dtype=int
    )

    # 3) 3D stats + gates
    def z_occupancy(L, i): return int(np.unique(np.where(L == i)[0]).size)
    def volume(L, i): return int((L == i).sum())

    zocc = {i: z_occupancy(labels_3d, i) for i in ids_touch_mid}
    vox = {i: volume(labels_3d, i) for i in ids_touch_mid}

    def z_ok(v):   return (v >= gates.z_min) and (gates.z_max is None or v <= gates.z_max)
    def vox_ok(v): return (v >= gates.vox_min) and (gates.vox_max is None or v <= gates.vox_max)

    # --- automatic "too-close doublet" rejection (OPTIONAL) ---
    # centroids + z-span only for labels that touch the middle slice
    props3d = regionprops(labels_3d.astype(np.int32))
    centroids: Dict[int, np.ndarray] = {}
    z_span: Dict[int, Tuple[int, int]] = {}

    for r in props3d:
        lbl = int(r.label)
        if lbl not in zocc:
            continue
        cz, cy, cx = r.centroid
        centroids[lbl] = np.array([cz, cy, cx], dtype=float)
        z0_r, y0_r, x0_r, z1_r, y1_r, x1_r = r.bbox
        z_span[lbl] = (int(z0_r), int(z1_r) - 1)

    close_to_drop: set[int] = set()
    ids_tm = list(ids_touch_mid)

    if enable_doublet_filter:
        for ii in range(len(ids_tm)):
            li = ids_tm[ii]
            if li not in centroids:
                continue
            for jj in range(ii + 1, len(ids_tm)):
                lj = ids_tm[jj]
                if lj not in centroids:
                    continue

                # require substantial overlap along Z
                zi0, zi1 = z_span[li]
                zj0, zj1 = z_span[lj]
                overlap = min(zi1, zj1) - max(zi0, zj0) + 1
                if overlap <= 0:
                    continue
                min_span = min(zi1 - zi0 + 1, zj1 - zj0 + 1)
                if overlap < 0.5 * min_span:
                    continue

                # distance between centroids (in voxel units)
                d = float(np.linalg.norm(centroids[li] - centroids[lj]))

                # approximate nuclear radii from volume (voxel sphere approx)
                ri = (3.0 * vox[li] / (4.0 * np.pi)) ** (1.0 / 3.0)
                rj = (3.0 * vox[lj] / (4.0 * np.pi)) ** (1.0 / 3.0)
                r_min = min(ri, rj)

                # if centers are too close relative to nuclear size → likely doublet
                if d < float(doublet_dist_frac) * r_min:
                    drop = li if vox[li] <= vox[lj] else lj
                    close_to_drop.add(drop)



    ids_fail_doublet = np.array(sorted(close_to_drop), dtype=int)
    ids_fail_z = np.array([i for i in ids_touch_mid if not z_ok(zocc[i])], int)
    ids_fail_vol = np.array([i for i in ids_touch_mid if not vox_ok(vox[i])], int)

    # Start from (touch-middle) AND (pass 2D area gate)
    base = set(ids_touch_mid)
    if ids_pass_area_3d.size:
        base = base & set(ids_pass_area_3d)

    ids_keep3d = np.array(
        sorted(
            base
            - set(ids_fail_area_3d)
            - set(ids_fail_z)
            - set(ids_fail_vol)
            - set(ids_fail_doublet)
        ),
        dtype=int,
    )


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
        ids_fail_z=ids_fail_z, ids_fail_vol=ids_fail_vol,
        ids_fail_doublet=ids_fail_doublet,
        ids_keep3d=ids_keep3d,
        ids_fail_area_small_3d=ids_fail_area_small_3d, 
        ids_fail_area_large_3d=ids_fail_area_large_3d,
        area_mid=area_mid, vox_dict=vox, zmid=zmid, gates=gates, debug=debug
    )

    touch_total = int(ids_touch_mid.size)
    keep3d_n = int(ids_keep3d.size)

    summary = dict(
        total_mid=int(lab_mid.size),
        failArea=int(ids_fail_area_3d.size),
        keep2d=int(ids_keep2d.size),
        small=int(ids_small.size),
        large=int(ids_large.size),
        touch_mid=touch_total,            # new name
        total_touch_mid=touch_total,      # alias for compatibility
        failZ=int(ids_fail_z.size),
        failVol=int(ids_fail_vol.size),
        failDoublet=int(ids_fail_doublet.size),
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
    if debug:
        print(
            "[QC] 3D (touch-middle): "
            f"total={summary['touch_mid']} | keep3D={summary['keep3d']} | "
            f"failArea={summary['failArea']} | "
            f"failZ={summary['failZ']} | failVol={summary['failVol']} | "
            f"failDoublet={summary['failDoublet']}"
        )
    return labels_keep3d, summary


def _save_debug_bundle(
    debug_dir: str,
    nuc: np.ndarray,
    labels_mid: np.ndarray,
    ids_small: np.ndarray,
    ids_large: np.ndarray,
    ids_keep2d: np.ndarray,
    labels_3d: np.ndarray,
    ids_touch_mid: np.ndarray,
    ids_fail_z: np.ndarray,
    ids_fail_vol: np.ndarray,
    ids_fail_doublet: np.ndarray,
    ids_keep3d: np.ndarray,
    ids_fail_area_small_3d: np.ndarray,   # <-- fix
    ids_fail_area_large_3d: np.ndarray,   # <-- fix
    area_mid: np.ndarray,
    vox_dict: Dict[int, int],
    zmid: int,
    gates: QCGates,
    debug: bool = False,
) -> None:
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

    # Priority: kept (1) highest.
    # So paint FAIL first, then 2D context, then KEPT last.
    _paint_ids_3d(ids_fail_z, 2)
    _paint_ids_3d(ids_fail_vol, 3)
    _paint_ids_3d(ids_fail_doublet, 3)

    ids_small_3d = ids_fail_area_small_3d
    ids_large_3d = ids_fail_area_large_3d
    m = (CAT == 0)
    CAT[m & np.isin(mid3d, ids_small_3d)] = 4
    CAT[m & np.isin(mid3d, ids_large_3d)] = 5

    # KEPT overrides everything
    _paint_ids_3d(ids_keep3d, 1)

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
        mpatches.Patch(color=cmap.colors[3], label="fail vol/doublet"),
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
        "failDoublet": int(np.size(ids_fail_doublet)),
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

# ---- Minimal Z-run QC constants (tune later if needed) ----
MIN_Z_KEEP = 4
MIN_NONZERO_PIX = 50
NUC_MEAN_MIN = 2500.0  # dataset-dependent; start here, adjust after 1-2 debug checks
# ---- Area-unimodal Z-run trim (NEW) ----
AREA_FRAC_KEEP = 0.20        # peak area 대비 20% 미만 slice는 잘라냄
AREA_MONO_TOL = 0.05         # 단조 감소 허용 오차 (5%)
PEAK_MARGIN = 1              # peak가 run의 끝(0 또는 last)에 있으면 끝을 잘라 peak를 내부로

def _trim_run_by_unimodal_area(run_z: List[int], z2area: Dict[int, int]) -> List[int]:
    """
    run_z 안에서 area(z)가 단봉 형태가 되도록 앞/뒤를 잘라낸다.
    - peak가 끝에 있으면 끝을 제거해서 peak를 내부로 만든다
    - peak 기준으로 양쪽은 '멀어질수록' area가 (대체로) 감소해야 한다 (약간의 tol 허용)
    - peak area 대비 너무 작은 tail도 제거
    """
    if not run_z:
        return []

    # areas along run
    areas = [int(z2area.get(int(z), 0)) for z in run_z]
    if max(areas) <= 0:
        return []

    # drop tiny tails by frac of peak
    peak_area = max(areas)
    thr = int(np.floor(peak_area * float(AREA_FRAC_KEEP)))
    keep_idx = [i for i, a in enumerate(areas) if a >= thr]
    if not keep_idx:
        return []
    i0, i1 = keep_idx[0], keep_idx[-1]
    run_z = run_z[i0:i1+1]
    areas = areas[i0:i1+1]

    # ensure peak not at edges (trim edges until peak is internal)
    while len(run_z) >= 3:
        p = int(np.argmax(areas))
        if p <= PEAK_MARGIN:
            run_z = run_z[1:]
            areas = areas[1:]
            continue
        if p >= len(run_z) - 1 - PEAK_MARGIN:
            run_z = run_z[:-1]
            areas = areas[:-1]
            continue
        break

    if len(run_z) < 3:
        return run_z

    p = int(np.argmax(areas))

    # left side: going left away from peak, area should not increase
    # i.e., areas[k] <= areas[k+1]*(1+tol). If violated, drop prefix up to k.
    cut_left = 0
    for k in range(p - 1, -1, -1):
        if areas[k] > areas[k + 1] * (1.0 + float(AREA_MONO_TOL)):
            cut_left = k + 1
            break

    # right side: going right away from peak, area should not increase
    # i.e., areas[k] <= areas[k-1]*(1+tol). If violated, drop suffix from k onward.
    cut_right = len(run_z)
    for k in range(p + 1, len(run_z)):
        if areas[k] > areas[k - 1] * (1.0 + float(AREA_MONO_TOL)):
            cut_right = k
            break

    run_z = run_z[cut_left:cut_right]
    return run_z


def _mean_nonzero(arr: np.ndarray) -> float:
    v = arr[arr > 0]
    return 0.0 if v.size == 0 else float(v.mean())


def _contiguous_runs(sorted_z: List[int]) -> List[List[int]]:
    runs: List[List[int]] = []
    cur: List[int] = []
    for z in sorted_z:
        if not cur or z == cur[-1] + 1:
            cur.append(z)
        else:
            runs.append(cur)
            cur = [z]
    if cur:
        runs.append(cur)
    return runs


def _choose_best_run(runs: List[List[int]], z2score: Dict[int, float]) -> List[int]:
    best: List[int] = []
    best_key = None
    for r in runs:
        s = sum(float(z2score.get(int(z), 0.0)) for z in r)
        key = (s, len(r))  # primary: score sum, tie-break: length
        if best_key is None or key > best_key:
            best_key = key
            best = r
    return best
def trim_labels_to_best_zrun(
    unified_stack: np.ndarray,                 # (Z,Y,X) labels, typically kept-only
    raw_multichannel: np.ndarray,              # (Z,C,Y,X)
    channel_mapping: Dict[str, int],           # must include "nuclear"
    min_z_keep: int = MIN_Z_KEEP,
    min_nonzero_pix: int = MIN_NONZERO_PIX,
    nuc_mean_min: float = NUC_MEAN_MIN,
    return_debug: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Apply per-cell nuclear Z-run QC *directly to the label stack*.

    For each label:
      1) Determine candidate Z where the label exists.
      2) Mark Z as valid if:
           - nonzero(DAPI within label) >= min_nonzero_pix
           - mean(DAPI>0 within label) >= nuc_mean_min
      3) Choose best contiguous run among valid Z (score = sum mean(DAPI>0)).
      4) If best_run length < min_z_keep: drop label entirely.
         Else: zero-out label voxels outside best_run.
      5) Reindex final labels to 1..N.

    Returns:
      trimmed_stack (uint32), optionally with debug dict.
    """
    assert unified_stack.ndim == 3, "unified_stack must be (Z,Y,X)"
    assert raw_multichannel.ndim == 4, "raw_multichannel must be (Z,C,Y,X)"
    Z = int(unified_stack.shape[0])

    nuc_idx = int(channel_mapping["nuclear"])
    nuc_vol_full = raw_multichannel[:, nuc_idx]  # (Z,Y,X)

    labels = [int(l) for l in np.unique(unified_stack) if l > 0]
    out = unified_stack.copy()

    dbg = {
        "dropped_labels": [],
        "kept_labels": [],
        "label_best_run": {},   # label -> [z...]
        "label_valid_z": {},    # label -> [z...]
    }

    for lab in labels:
        # where label exists at all
        m3d = (out == lab)
        if not m3d.any():
            continue

        z_has = np.where(m3d.any(axis=(1, 2)))[0]
        if z_has.size == 0:
            out[m3d] = 0
            dbg["dropped_labels"].append(lab)
            continue

        z_scores: Dict[int, float] = {}
        z_valid: List[int] = []

        for z in z_has:
            m2d = m3d[int(z)]
            if not m2d.any():
                continue

            vals = nuc_vol_full[int(z)][m2d]
            if vals.size == 0:
                continue

            nz = int((vals > 0).sum())
            mnz = _mean_nonzero(vals)

            if nz < int(min_nonzero_pix):
                continue
            if mnz < float(nuc_mean_min):
                continue

            zi = int(z)
            z_scores[zi] = float(mnz)
            z_valid.append(zi)

        if not z_valid:
            # no valid Z -> drop cell entirely
            out[m3d] = 0
            dbg["dropped_labels"].append(lab)
            continue

        z_valid = sorted(set(z_valid))
        runs = _contiguous_runs(z_valid)
        best_run = _choose_best_run(runs, z_scores)

        dbg["label_valid_z"][lab] = list(map(int, z_valid))
        dbg["label_best_run"][lab] = list(map(int, best_run))

        if len(best_run) < int(min_z_keep):
            out[m3d] = 0
            dbg["dropped_labels"].append(lab)
            continue

        # zero out voxels outside best run
        keepz = np.zeros(Z, dtype=bool)
        keepz[np.array(best_run, dtype=int)] = True
        badz = ~keepz
        if badz.any():
            mask_bad = (out == lab) & badz[:, None, None]
            out[mask_bad] = 0

        dbg["kept_labels"].append(lab)

    # --- reindex compactly to 1..N ---
    u = np.unique(out)
    u = u[u > 0]
    if u.size:
        lut = np.zeros(int(u.max()) + 1, dtype=np.uint32)
        lut[u] = np.arange(1, u.size + 1, dtype=np.uint32)
        out = lut[out]
    else:
        out = out.astype(np.uint32)

    if return_debug:
        # after reindex, label ids changed; debug above uses original ids
        dbg["final_n_labels"] = int(np.unique(out)[np.unique(out) > 0].size)
        return out.astype(np.uint32), dbg

    return out.astype(np.uint32)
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
    output_size: int = 64,
    border_margin_px: int = 2,
    drop_if_crop_outside: bool = True,
    drop_if_nuc_touches_patch_border: bool = True,
    centroid_slice: str = "middle_of_valid",

    # Z-run QC (explicit, but defaults match your globals)
    min_z_keep: int = MIN_Z_KEEP,
    min_nonzero_pix: int = MIN_NONZERO_PIX,
    nuc_mean_min: float = NUC_MEAN_MIN,

    # CD3 post-processing controls
    cd3_intensity_threshold: float = 1600.0,   # mean < thr -> blank
    nuclear_fill_dilate_px: int = 3,           # union Otsu with (dilated) DAPI mask
    assume_labels_already_ztrimmed: bool = False,
) -> List[dict]:
    """
    Builds a dict per cell containing 3D crops for nuclear + markers, with masks.

    Key behaviour:
      • Per-cell nuclear Z QC selects valid slices using:
        - nonzero pixel count and mean intensity gates
        - best contiguous Z-run (max score sum)
        - optional unimodal area trimming within that run
      • valid_z 밖은 DAPI/marker 모두 마스크로 제거
    """
    assert raw_multichannel.ndim == 4, "raw_multichannel must be (Z, C, Y, X)"
    assert unified_stack.ndim == 3, "unified_stack must be (Z, Y, X)"
    Z, C, Y, X = raw_multichannel.shape

    per_channel_expansion = {str(k).lower(): int(v) for k, v in (per_channel_expansion or {}).items()}
    per_channel_ring = per_channel_ring or {}  # kept for API compatibility (unused)

    cells: List[dict] = []
    labels = [int(l) for l in np.unique(unified_stack) if l > 0]

    nuc_idx = int(channel_mapping["nuclear"])
    nuc_vol_full = raw_multichannel[:, nuc_idx]  # (Z, Y, X)

    def maybe_norm(vol: np.ndarray) -> np.ndarray:
        if not normalize_channels:
            return vol.astype(np.float32)
        lo = float(np.percentile(vol, norm_percentiles[0]))
        hi = float(np.percentile(vol, norm_percentiles[1]))
        vol = np.clip(vol, lo, hi)
        return ((vol - lo) / (hi - lo + 1e-8)).astype(np.float32)

    for lab in labels:
        # base nuclear mask for this label
        nuc_mask = (unified_stack == lab)  # (Z, Y, X) bool
        if not nuc_mask.any():
            continue

        z_has = np.where(nuc_mask.any(axis=(1, 2)))[0]
        if z_has.size == 0:
            continue

        valid_z = np.zeros(Z, dtype=bool)

        if assume_labels_already_ztrimmed:
            valid_z[z_has] = True
        else:
            z_scores: Dict[int, float] = {}
            z_valid: List[int] = []

            for z in z_has:
                m2d = nuc_mask[int(z)]
                if not m2d.any():
                    continue

                vals = nuc_vol_full[int(z)][m2d]
                if vals.size == 0:
                    continue

                nz = int((vals > 0).sum())
                mnz = _mean_nonzero(vals)

                if nz < int(min_nonzero_pix):
                    continue
                if mnz < float(nuc_mean_min):
                    continue

                zi = int(z)
                z_scores[zi] = float(mnz)
                z_valid.append(zi)

            if not z_valid:
                continue

            z_valid = sorted(set(z_valid))
            runs = _contiguous_runs(z_valid)
            best_run = _choose_best_run(runs, z_scores)

            # unimodal area trim: area(z)=#pixels of nuc_mask at that z
            z2area = {int(z): int(nuc_mask[int(z)].sum()) for z in z_has}
            best_run = _trim_run_by_unimodal_area(best_run, z2area)

            if len(best_run) < int(min_z_keep):
                continue

            valid_z[np.array(best_run, dtype=int)] = True

        # apply Z-trim
        nuc_mask = nuc_mask & valid_z[:, None, None]
        z_has_trim = np.where(nuc_mask.any(axis=(1, 2)))[0]
        if z_has_trim.size == 0:
            continue

        # centroid slice 결정 (trimmed 기준)
        if centroid_slice == "zmid":
            zc = int(Z // 2)
            if not nuc_mask[zc].any():
                zc = int(z_has_trim[len(z_has_trim)//2])
            cy, cx = _centroid_yx_from_mask_2d(nuc_mask[zc])
            if cy < 0:
                continue

        elif centroid_slice == "3d":
            ys, xs = np.where(nuc_mask.any(axis=0))
            if ys.size == 0:
                continue
            cy = int(np.round(ys.mean()))
            cx = int(np.round(xs.mean()))
            zc = int(z_has_trim[len(z_has_trim)//2])

        else:
            # "middle_of_valid"
            zc = int(z_has_trim[len(z_has_trim)//2])
            cy, cx = _centroid_yx_from_mask_2d(nuc_mask[zc])
            if cy < 0:
                continue

        # fixed crop window
        crop_y0, crop_y1, crop_x0, crop_x1 = _crop_bounds_centered(cy, cx, int(output_size))

        if drop_if_crop_outside:
            if crop_y0 < 0 or crop_x0 < 0 or crop_y1 > Y or crop_x1 > X:
                continue

        nuc_mask_crop = nuc_mask[:, crop_y0:crop_y1, crop_x0:crop_x1]

        # border-touch 검사 (trimmed 기준)
        if drop_if_nuc_touches_patch_border:
            any_touch = False
            for zz in z_has_trim:
                m2d = nuc_mask_crop[int(zz)]
                if m2d.any() and _touches_border(m2d, margin=int(border_margin_px)):
                    any_touch = True
                    break
            if any_touch:
                continue

        # marker masks (marker도 valid_z 밖은 무조건 False)
        marker_masks: Dict[str, np.ndarray] = {}
        for name, ch in channel_mapping.items():
            if name == "nuclear":
                continue
            dist = int(per_channel_expansion.get(str(name).lower(), expansion_radius))
            if dist > 0:
                expanded = (expand_labels(unified_stack.astype(np.int32), distance=dist) == lab)
            else:
                expanded = (unified_stack == lab)
            expanded = expanded & valid_z[:, None, None]
            marker_masks[name] = expanded

        # cell dict
        cell = {
            "cell_id": int(lab),
            "crop_yx": (int(crop_y0), int(crop_y1), int(crop_x0), int(crop_x1)),
            "z_valid": z_has_trim.astype(int).tolist(),
            "nuclear_3d": None,
            "nuclear_mask_3d": None,
            "markers": {},
            "marker_masks_3d": {},
        }

        # nuclear crop
        cell["nuclear_mask_3d"] = nuc_mask_crop.astype(np.uint8)
        nuc_crop = nuc_vol_full[:, crop_y0:crop_y1, crop_x0:crop_x1].astype(np.float32)
        cell["nuclear_3d"] = maybe_norm(nuc_crop * cell["nuclear_mask_3d"])

        # marker crops
        for name, ch in channel_mapping.items():
            if name == "nuclear":
                continue

            name_l = str(name).lower()
            vol = raw_multichannel[:, int(ch)].astype(np.float32)  # (Z,Y,X)
            crop = vol[:, crop_y0:crop_y1, crop_x0:crop_x1]        # (Z,Yo,Xo)
            vic_mask = marker_masks[name][:, crop_y0:crop_y1, crop_x0:crop_x1].astype(bool)

            if name_l == "cd3":
                Zc = crop.shape[0]
                out_cd3 = np.zeros_like(crop, dtype=np.float32)
                nuc_local = cell["nuclear_mask_3d"].astype(bool)
                se = disk(int(nuclear_fill_dilate_px)) if nuclear_fill_dilate_px > 0 else None

                for zz in range(Zc):
                    plane = crop[zz]
                    roi = plane[vic_mask[zz]]
                    mean_val = float(roi.mean()) if roi.size else 0.0
                    if mean_val < float(cd3_intensity_threshold):
                        continue
                    if plane.max() <= plane.min():
                        continue

                    thr = threshold_otsu(plane)
                    otsu_fg = plane > thr
                    nuc_fill = binary_dilation(nuc_local[zz], footprint=se) if se is not None else nuc_local[zz]
                    final_mask = (otsu_fg | nuc_fill) & vic_mask[zz]
                    out_cd3[zz] = plane * final_mask.astype(np.float32)

                cell["markers"][name] = maybe_norm(out_cd3)
                cell["marker_masks_3d"][name] = (out_cd3 > 0).astype(np.uint8)

            else:
                m = crop * vic_mask.astype(np.float32)
                cell["markers"][name] = maybe_norm(m)
                cell["marker_masks_3d"][name] = vic_mask.astype(np.uint8)

        cells.append(cell)

    return cells


def extract_cell_features_with_markers(
    unified_stack: np.ndarray,              # (Z,Y,X) kept-only, reindexed 1..N
    raw_multichannel: np.ndarray,           # (Z,C,Y,X)
    channel_mapping: Dict[str, int],
    expansion_radius: int = 0,              # default expansion if not overridden
    per_channel_expansion: Optional[Dict[str, int]] = None,  # e.g. {"CD3":6,"CD4":6,...}
    do_max_projection: bool = True,
    output_size: Optional[int] = None,
) -> List[dict]:
    """
    Filled-ROI features per kept cell, but ROI is computed PER MARKER:
      - For each marker channel (non-nuclear), compute mean intensity inside the
        expanded mask of that cell.
      - Expansion per marker is controlled by per_channel_expansion[name],
        otherwise falls back to expansion_radius.
      - If do_max_projection=True: use 2D MIP of both image and ROI mask.
    """
    assert unified_stack.ndim == 3 and raw_multichannel.ndim == 4
    per_channel_expansion = {str(k).lower(): int(v) for k, v in (per_channel_expansion or {}).items()}
   

    labels = [int(l) for l in np.unique(unified_stack) if l > 0]
    results: List[dict] = []

    for lab in labels:
        entry = {'cell_id': lab, 'markers': {}}

        for name, ch in channel_mapping.items():
            if name == 'nuclear':
                continue

            name_l = str(name).lower()
            dist = int(per_channel_expansion.get(name_l, expansion_radius))

            # ROI mask for this (cell, marker)
            if dist > 0:
                roi_mask3d = (expand_labels(unified_stack.astype(np.int32), distance=dist) == lab)
            else:
                roi_mask3d = (unified_stack == lab)

            vol = raw_multichannel[:, int(ch)]  # (Z,Y,X)
    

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
    return brushfire_combine_stacks(
        seg_slices, pivot="auto", iou_thr=iou_thr, no_new_cells=strict
    )