#!/usr/bin/env python3
"""
qc_segmentation.py — STRICT / ROBUST QC for nuclear segmentation

Highlights
----------
• Strict QC (nuclei-first): 2D MIP StarDist coherence, shape gates,
  doublet DT peaks, Z-consistency (≥ slices, unimodal Z-profile, focus peak near middle),
  and channel sanity (pairwise corr; leakage).
• Scored decision: keep only if score ≥ threshold AND no hard-fail.
• Backwards-compatible size/intensity QC with adaptive (MAD/IQR) bounds.
• Histogram helpers for interactive threshold tuning.
• Safe perimeter wrapper (neighborhood vs neighbourhood).
• Lightweight, no hidden globals; StarDist optional.

Shapes
------
- unified_stack: (Z, Y, X) integer labels
- raw_multichannel: (Z, C, Y, X) floats/ints
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

from skimage.filters import laplace
from skimage.measure import regionprops, perimeter as sk_perimeter
from skimage.morphology import convex_hull_image
from skimage.feature import peak_local_max

try:
    from stardist.models import StarDist2D
except Exception:  # optional dependency
    StarDist2D = object  # type: ignore


__all__ = [
    "QCParams",
    "run_strict_qc",
    "save_qc_report",
    "remove_single_slice_labels",
    "filter_3d_labels_by_size_and_intensity",
    "filter_labels_by_adaptive_outliers",
    "compute_qc_distributions",
    "plot_label_size_histogram",
    "plot_2d_pixel_size_histogram",
    "plot_z_occupancy_histogram",
    "plot_dapi_intensity_histogram",
    "apply_and_save_strict_qc",
]


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def _safe_perimeter(mask2d: np.ndarray) -> float:
    """Robust perimeter across scikit-image versions."""
    try:
        return float(sk_perimeter(mask2d, neighborhood=8))
    except TypeError:
        return float(sk_perimeter(mask2d, neighbourhood=8))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    uni = float(np.logical_or(a, b).sum())
    return (inter / (uni + 1e-8)) if uni > 0 else 0.0


def _centroid(mask2d: np.ndarray) -> Tuple[float, float]:
    if not mask2d.any():
        return (0.0, 0.0)
    rps = regionprops(mask2d.astype(np.uint8))
    if not rps:
        return (0.0, 0.0)
    cy, cx = rps[0].centroid
    return float(cx), float(cy)


def _equivalent_radius(mask2d: np.ndarray) -> float:
    A = float(mask2d.sum())
    return float(np.sqrt(A / np.pi))


# -----------------------------------------------------------------------------
# Back-compat helpers (kept minimal)
# -----------------------------------------------------------------------------
def _z_occupancy(unified_stack: np.ndarray, lbl: int) -> int:
    return np.unique(np.where(unified_stack == lbl)[0]).size


def _max_2d_area(unified_stack: np.ndarray, lbl: int) -> int:
    z_idx = np.unique(np.where(unified_stack == lbl)[0])
    if z_idx.size == 0:
        return 0
    return int(max((unified_stack[z] == lbl).sum() for z in z_idx))


def _label_voxel_count(unified_stack: np.ndarray, lbl: int) -> int:
    return int((unified_stack == lbl).sum())


def _dapi_stats_for_label(unified_stack: np.ndarray,
                          raw_volume: np.ndarray,
                          nuclear_idx: int,
                          lbl: int) -> Tuple[float, float]:
    # shapes: unified_stack (Z,Y,X), raw_volume (Z,C,Y,X)
    z, y, x = np.where(unified_stack == lbl)
    if z.size == 0:
        return 0.0, 0.0
    vals = raw_volume[z, nuclear_idx, y, x]
    if vals.size == 0:
        return 0.0, 0.0
    mean_val = float(vals.mean())
    frac_nz = float((vals > 0).mean())
    return mean_val, frac_nz
# -----------------------------------------------------------------------------
# Z-run trimming (DAPI-anchored) — makes QC consistent with best contiguous Z-band
# -----------------------------------------------------------------------------
ZRUN_MIN_NONZERO_PIX = 50
ZRUN_NUC_MEAN_MIN = 2500.0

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
        key = (s, len(r))  # primary: sum score, tie-break: length
        if best_key is None or key > best_key:
            best_key = key
            best = r
    return best

def _best_zrun_mask_for_label(
    nuc_mask3d: np.ndarray,      # (Z,Y,X) bool
    dapi_vol: np.ndarray,        # (Z,Y,X) float
    min_z_keep: int,
    min_nonzero_pix: int,
    nuc_mean_min: float,
) -> np.ndarray:
    """Return boolean Z mask (Z,) for the best contiguous run; empty if fail."""
    Z = int(nuc_mask3d.shape[0])
    z_has = np.where(nuc_mask3d.any(axis=(1, 2)))[0]
    if z_has.size == 0:
        return np.zeros(Z, dtype=bool)

    z_scores: Dict[int, float] = {}
    z_valid: List[int] = []

    for z in z_has:
        m = nuc_mask3d[int(z)]
        vals = dapi_vol[int(z)][m]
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
        return np.zeros(Z, dtype=bool)

    z_valid = sorted(set(z_valid))
    runs = _contiguous_runs(z_valid)
    best_run = _choose_best_run(runs, z_scores)

    if len(best_run) < int(min_z_keep):
        return np.zeros(Z, dtype=bool)

    out = np.zeros(Z, dtype=bool)
    out[np.array(best_run, dtype=int)] = True
    return out


# -----------------------------------------------------------------------------
# Robust bounds (MAD / IQR) for adaptive outlier filtering
# -----------------------------------------------------------------------------
def _robust_bounds_mad(values: np.ndarray, k: float = 3.5) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (0.0, 0.0)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    sigma = 1.4826 * mad
    lo = med - k * sigma
    hi = med + k * sigma
    return float(max(lo, 0.0)), float(max(hi, 0.0))


def _robust_bounds_iqr(values: np.ndarray, whisker: float = 1.5) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (0.0, 0.0)
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lo = q1 - whisker * iqr
    hi = q3 + whisker * iqr
    return float(max(lo, 0.0)), float(max(hi, 0.0))


def _compute_adaptive_bounds(values: np.ndarray,
                             method: str = "MAD",
                             k: float = 3.5,
                             whisker: float = 1.5) -> Tuple[int, int]:
    if method.upper() == "MAD":
        lo, hi = _robust_bounds_mad(values, k=k)
    else:
        lo, hi = _robust_bounds_iqr(values, whisker=whisker)
    return int(np.floor(lo)), int(np.ceil(hi))


# -----------------------------------------------------------------------------
# Strict QC parameterization (RELAXED by default to mirror Middle‑Z QC)
# -----------------------------------------------------------------------------
@dataclass
class QCParams:
    # 2D MIP vs projection (score-only; defaults won’t veto because keep_score=0)
    iou2d_min: float = 0.65
    area_ratio_low: float = 0.7
    area_ratio_high: float = 1.4
    centroid_frac_of_r_max: float = 0.33  # centroid delta <= r/3

    # projection shape gates (score-only by default)
    circularity_min: float = 0.80
    solidity_min: float = 0.90
    max_concavity_ratio: float = 0.08  # (hull_area - area)/hull_area

    # doublet detection (set permissive by default: no hard-fail)
    dt_min_distance: int = 2
    dt_threshold_rel: float = 0.15
    dt_allow_peaks: int = 999  # ← effectively disable SNOWMAN hard-fail

    # Z gates (this is your only hard gate by default)
    min_required_z_slices: int = 4
    z_peak_within_middle: int = 1  # ±1 slices (score only)
    bimodal_rel: float = 0.30
    # Z-run trimming (DAPI-anchored)
    use_zrun_trim: bool = True
    zrun_min_nonzero_pix: int = ZRUN_MIN_NONZERO_PIX
    zrun_nuc_mean_min: float = ZRUN_NUC_MEAN_MIN

    # dataset-relative volume band (OFF by default)
    use_volume_percentiles: bool = False
    volume_p_low: float = 5.0
    volume_p_high: float = 95.0
    volume_hi_tolerance: float = 1.30

    # border (kept for parity; unused here)
    drop_border_touching: bool = False

    # channel checks (made non-blocking by default)
    channel_corr_max: float = 1.0     # ← disable CHANNEL_DUP hard-fail
    leakage_max_ratio: float = 1e9    # ← disable LEAKAGE hard-fail

    # decision rule (score can’t veto when 0)
    keep_score: int = 0               # ← only hard-fails can drop a cell
    score_threshold: Optional[int] = None  # alias

    def __post_init__(self):
        if self.score_threshold is not None:
            self.keep_score = int(self.score_threshold)

    # Convenience presets
    @staticmethod
    def relaxed() -> "QCParams":
        """Match the Middle‑Z QC spirit: Z≥4 gate only; no size/dup/leakage/doublet veto."""
        return QCParams()

    @staticmethod
    def strict() -> "QCParams":
        """Original strict behavior (turn the hard checks back on)."""
        return QCParams(
            min_required_z_slices=7,
            use_volume_percentiles=True,
            dt_allow_peaks=1,
            channel_corr_max=0.995,
            leakage_max_ratio=0.10,
            keep_score=80,
        )


# -----------------------------------------------------------------------------
# Strict QC helpers
# -----------------------------------------------------------------------------
def _focus_scores_variance_of_laplacian(vol: np.ndarray) -> np.ndarray:
    """Variance of Laplacian per slice as a focus proxy. vol: (Z,Y,X)."""
    return np.asarray([float(np.var(laplace(vol[z]))) for z in range(vol.shape[0])],
                      dtype=np.float32)


def _z_profile_unimodal(scores: np.ndarray, rel: float = 0.30) -> bool:
    """At most one strong local maximum (>= rel*max)."""
    if scores.size < 3:
        return True
    maxv = float(scores.max())
    if maxv <= 0:
        return True
    peaks = (np.r_[True, scores[1:] > scores[:-1]] &
             np.r_[scores[:-1] > scores[1:], True])
    peak_vals = scores[peaks]
    n_strong = int(np.sum(peak_vals >= rel * maxv))
    return n_strong <= 1


def _region_circularity(mask2d: np.ndarray) -> float:
    if not mask2d.any():
        return 0.0
    A = float(mask2d.sum())
    P = _safe_perimeter(mask2d)
    if P <= 0:
        return 0.0
    return float(4.0 * np.pi * A / (P ** 2 + 1e-8))


def _region_solidity(mask2d: np.ndarray) -> Tuple[float, float]:
    if not mask2d.any():
        return 0.0, 0.0
    hull = convex_hull_image(mask2d)
    A = float(mask2d.sum()); H = float(hull.sum())
    if H <= 0:
        return 0.0, 0.0
    return A / H, (H - A) / H


def _count_dt_peaks(nuc_mask3d: np.ndarray, min_dist: int, thr_rel: float) -> int:
    dist = ndi.distance_transform_edt(nuc_mask3d)
    if dist.max() <= 0:
        return 0
    coords = peak_local_max(
        dist,
        min_distance=max(1, int(min_dist)),
        threshold_rel=float(thr_rel),
        exclude_border=False,
        footprint=np.ones((3, 3, 3), dtype=bool),
    )
    return int(coords.shape[0])


def _pairwise_channel_corr(cropped_vol_CZYX: np.ndarray, mask3d: np.ndarray) -> float:
    """Return max abs Pearson corr across channel pairs inside mask.
    cropped_vol_CZYX: (C, Z, Y, X), mask3d: (Z, Y, X)
    """
    C = cropped_vol_CZYX.shape[0]
    if C <= 1:
        return 0.0
    vals = []
    for c in range(C):
        v = cropped_vol_CZYX[c][mask3d > 0].ravel()
        vals.append(v.astype(np.float32))
    max_corr = 0.0
    for i in range(C):
        for j in range(i + 1, C):
            a, b = vals[i], vals[j]
            if float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
                continue
            if a.size < 10 or b.size < 10:
                continue
            a = a - a.mean(); b = b - b.mean()
            na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
            if na == 0 or nb == 0:
                continue  # or corr = 0.0
            corr = float(np.dot(a, b) / (na * nb + 1e-8))
            max_corr = max(max_corr, abs(corr))
    return max_corr


def _coherence_score(metrics: Dict[str, float], params: QCParams) -> int:
    score = 0.0
    # IoU2D (0.5->0.65 maps to 0->40)
    iou = metrics.get('iou2d', 0.0)
    score += np.clip((iou - 0.50) / (params.iou2d_min - 0.50 + 1e-8), 0, 1) * 40.0
    # area ratio band +20
    ar = metrics.get('area_ratio', 0.0)
    if ar > 0:
        if ar < params.area_ratio_low:
            score += np.clip((ar - 0.50) / (params.area_ratio_low - 0.50 + 1e-8), 0, 1) * 20.0
        elif ar > params.area_ratio_high:
            score += np.clip((2.0 - ar) / (2.0 - params.area_ratio_high + 1e-8), 0, 1) * 20.0
        else:
            score += 20.0
    # circularity (0.7->0.8 maps to 0->15)
    circ = metrics.get('circularity', 0.0)
    score += np.clip((circ - 0.70) / (params.circularity_min - 0.70 + 1e-8), 0, 1) * 15.0
    # solidity (+10)
    if metrics.get('solidity', 0.0) >= params.solidity_min:
        score += 10.0
    # single DT peak (+10)
    if int(metrics.get('dt_peaks', 99)) <= params.dt_allow_peaks:
        score += 10.0
    # z-peak near middle (+5)
    if metrics.get('z_peak_in_middle', 0.0) >= 1.0:
        score += 5.0
    return int(round(score))


# -----------------------------------------------------------------------------
# Strict QC main API
# -----------------------------------------------------------------------------
def run_strict_qc(
    unified_stack: np.ndarray,              # (Z, Y, X) integer labels
    raw_multichannel: np.ndarray,           # (Z, C, Y, X)
    channel_mapping: Dict[str, int],
    stardist2d_model: Optional[StarDist2D] = None,
    params: Optional[QCParams] = None,
) -> Tuple[List[dict], List[int], np.ndarray]:
    """
    Compute strict QC metrics and decisions per label.

    Returns
    -------
    qc_rows : List[dict]
        Metrics per label (score, keep, and reason codes).
    kept_ids : List[int]
        Original label IDs that passed QC.
    kept_labels : np.ndarray
        New labeled stack (Z,Y,X) where kept labels are reindexed 1..N.
    """
    params = params or QCParams()
    Z, C, Y, X = raw_multichannel.shape
    nuc_idx = int(channel_mapping['nuclear'])

    # 2D StarDist on DAPI MIP for coherence check (optional)
    mip_labels2d = None
    if stardist2d_model is None:
        try:
            stardist2d_model = StarDist2D.from_pretrained('2D_versatile_fluo')  # type: ignore
        except Exception:
            stardist2d_model = None

    if stardist2d_model is not None:
        dapi_mip = raw_multichannel[:, nuc_idx, :, :].max(axis=0).astype(np.float32)
        lo = float(np.percentile(dapi_mip, 1.0))
        hi = float(np.percentile(dapi_mip, 99.9))
        dapi_mip = (np.clip(dapi_mip, lo, hi) - lo) / (hi - lo + 1e-8)
        mip_labels2d, _ = stardist2d_model.predict_instances(dapi_mip)  # type: ignore
        
    mip_regs = None
    mip_centroids = None
    if mip_labels2d is not None:
        mip_regs = regionprops(mip_labels2d.astype(np.int32))
        # (label, cx, cy)
        mip_centroids = np.array(
            [(r.label, float(r.centroid[1]), float(r.centroid[0])) for r in mip_regs],
            dtype=np.float32
        )

    # dataset-wide volume band
    labels_all = [int(l) for l in np.unique(unified_stack) if l > 0]
    vols = np.array([_label_voxel_count(unified_stack, l) for l in labels_all], dtype=float)
    p_low = p_high = None
    if params.use_volume_percentiles and len(vols) >= 10:
        p_low = np.percentile(vols, params.volume_p_low)
        p_high = np.percentile(vols, params.volume_p_high)

    qc_rows: List[dict] = []
    kept_ids: List[int] = []

    for cid in labels_all:
        hard_fail: List[str] = []

        nuc_mask3d = (unified_stack == cid)        # (Z,Y,X)

        # Optional: trim to best contiguous Z-run using DAPI (robust against stray slices)
        if params.use_zrun_trim:
            dapi_vol = raw_multichannel[:, nuc_idx, :, :].astype(np.float32)
            z_keep = _best_zrun_mask_for_label(
                nuc_mask3d=nuc_mask3d,
                dapi_vol=dapi_vol,
                min_z_keep=int(params.min_required_z_slices),
                min_nonzero_pix=int(params.zrun_min_nonzero_pix),
                nuc_mean_min=float(params.zrun_nuc_mean_min),
            )
            if not z_keep.any():
                hard_fail.append('ZRUN')
                nuc_mask3d = np.zeros_like(nuc_mask3d, dtype=bool)
            else:
                nuc_mask3d = nuc_mask3d & z_keep[:, None, None]

        proj2d = nuc_mask3d.max(axis=0)            # (Y,X)


        # Z presence & focus profile
        z_presence = nuc_mask3d.reshape(Z, -1).any(axis=1)
        z_count = int(z_presence.sum())
        if z_count < params.min_required_z_slices:
            hard_fail.append('Z<min')

        nuc_float = raw_multichannel[:, nuc_idx, :, :].astype(np.float32) * nuc_mask3d
        foc = _focus_scores_variance_of_laplacian(nuc_float)
        z_indices = np.where(z_presence)[0]
        z_peak_in_middle = 0.0
        if z_indices.size > 0:
            mid = (z_indices[0] + z_indices[-1]) / 2.0
            foc2 = foc.copy()
            foc2[~z_presence] = -1e9  # ignore empty slices
            peak = int(np.argmax(foc2))
            if abs(peak - mid) <= params.z_peak_within_middle:
                z_peak_in_middle = 1.0
        # unimodality should also consider only present slices
        z_unimodal = _z_profile_unimodal(foc[z_presence], rel=params.bimodal_rel)

        # 2D MIP coherence
        iou2d = 0.0; area_ratio = 0.0; centroid_delta_ok = False
        if mip_labels2d is not None:
            proj_centroid = _centroid(proj2d)
            proj_radius = _equivalent_radius(proj2d)
            match_label = 0; best_d = 1e9
            if mip_centroids is not None and mip_centroids.size > 0:
                proj_centroid = _centroid(proj2d)
                dx = mip_centroids[:, 1] - proj_centroid[0]
                dy = mip_centroids[:, 2] - proj_centroid[1]
                k = int(np.argmin(dx*dx + dy*dy))
                match_label = int(mip_centroids[k, 0])
                best_d = float(np.sqrt(dx[k]*dx[k] + dy[k]*dy[k]))
            mip_match = (mip_labels2d == match_label)
            iou2d = _iou(proj2d, mip_match)
            area_ratio = float(proj2d.sum()) / float(mip_match.sum() + 1e-8) if mip_match.any() else 0.0
            centroid_delta_ok = (best_d <= params.centroid_frac_of_r_max * max(1.0, proj_radius))

        # Shape gates (projection)
        circularity = _region_circularity(proj2d)
        solidity, concavity_ratio = _region_solidity(proj2d)

        # Doublet (3D DT-peaks)
        dt_peaks = _count_dt_peaks(nuc_mask3d, params.dt_min_distance, params.dt_threshold_rel)
        if dt_peaks > params.dt_allow_peaks:
            hard_fail.append('SNOWMAN')

        # Size band (dataset-relative)
        vol = int(nuc_mask3d.sum())
        size_ok = True
        if p_low is not None and p_high is not None:
            hi = float(p_high) * params.volume_hi_tolerance
            size_ok = (vol >= float(p_low)) and (vol <= hi)
        if not size_ok:
            hard_fail.append('SIZE')

        # Channel duplication + leakage (on bbox crop)
        if nuc_mask3d.any():
            z_idx, y_idx, x_idx = np.where(nuc_mask3d)
            z0, z1 = int(z_idx.min()), int(z_idx.max()) + 1
            y0, y1 = int(y_idx.min()), int(y_idx.max()) + 1
            x0, x1 = int(x_idx.min()), int(x_idx.max()) + 1

            # mask crop MUST be defined before corr/leakage computations
            nmask_crop = nuc_mask3d[z0:z1, y0:y1, x0:x1]

            Cstack = []
            nuc_raw_crop = raw_multichannel[z0:z1, nuc_idx, y0:y1, x0:x1].astype(np.float32)
            Cstack.append(nuc_raw_crop)
            for name, ch in channel_mapping.items():
                if name == 'nuclear':
                    continue
                Cstack.append(raw_multichannel[z0:z1, int(ch), y0:y1, x0:x1].astype(np.float32))
            Cstack = np.stack(Cstack, axis=0) if len(Cstack) > 1 else np.asarray(Cstack)

            max_corr = _pairwise_channel_corr(Cstack, nmask_crop) if Cstack.ndim == 4 else 0.0
            if max_corr > params.channel_corr_max:
                hard_fail.append('CHANNEL_DUP')

            leakage_ok = True
            leakage_max_observed = 0.0
            for name, ch in channel_mapping.items():
                if name == 'nuclear':
                    continue
                vol_crop = raw_multichannel[z0:z1, int(ch), y0:y1, x0:x1].astype(np.float32)
                inside = float(vol_crop[nmask_crop].sum())
                outside = float(vol_crop[~nmask_crop].sum())
                if inside > 0:
                    ratio = outside / (inside + 1e-8)
                    leakage_max_observed = max(leakage_max_observed, ratio)
                    if ratio > params.leakage_max_ratio:
                        leakage_ok = False
            if not leakage_ok:
                hard_fail.append('LEAKAGE')
        else:
            max_corr = 0.0
            leakage_max_observed = 0.0

        metrics = {
            'cell_id': cid,
            'vol': vol,
            'z_count': z_count,
            'z_peak_in_middle': float(z_peak_in_middle),
            'z_unimodal': float(1.0 if z_unimodal else 0.0),
            'iou2d': float(iou2d),
            'area_ratio': float(area_ratio),
            'centroid_ok': float(1.0 if centroid_delta_ok else 0.0),
            'circularity': float(circularity),
            'solidity': float(solidity),
            'concavity_ratio': float(concavity_ratio),
            'dt_peaks': int(dt_peaks),
            'size_ok': float(1.0 if size_ok else 0.0),
            'channel_max_corr': float(max_corr),
            'leakage_max_ratio': float(leakage_max_observed),
        }

        score = _coherence_score(metrics, params)
        keep = (len(hard_fail) == 0) and (score >= params.keep_score)

        row = dict(metrics)
        row.update({
            'keep': int(1 if keep else 0),
            'score': int(score),
            'hard_fail': ';'.join(hard_fail)
        })
        qc_rows.append(row)
        if keep:
            kept_ids.append(cid)

    kept_labels = _reindex_to_kept(unified_stack, kept_ids)
    return qc_rows, kept_ids, kept_labels


def _reindex_to_kept(unified_stack: np.ndarray, kept_ids: List[int]) -> np.ndarray:
    if len(kept_ids) == 0:
        return np.zeros_like(unified_stack, dtype=np.uint32)
    kept_ids = sorted(int(i) for i in kept_ids)
    lut = np.zeros(int(unified_stack.max()) + 1, dtype=np.uint32)
    for new_id, old_id in enumerate(kept_ids, start=1):
        lut[old_id] = new_id
    return lut[unified_stack]


def save_qc_report(qc_rows: List[dict], out_csv_path: str) -> None:
    if not qc_rows:
        return
    keys = list(qc_rows[0].keys())
    os.makedirs(os.path.dirname(out_csv_path) or '.', exist_ok=True)
    with open(out_csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in qc_rows:
            w.writerow(r)


# -----------------------------------------------------------------------------
# Back-compat: classic QC by size/intensity (adaptive bounds optional)
# -----------------------------------------------------------------------------
def remove_single_slice_labels(unified_stack: np.ndarray, min_slices: int = 3) -> np.ndarray:
    out = unified_stack.copy()
    labels = np.unique(out)
    labels = labels[labels > 0]
    for lbl in labels:
        if _z_occupancy(out, lbl) < int(min_slices):
            out[out == lbl] = 0
    return out


def filter_3d_labels_by_size_and_intensity(
    unified_stack: np.ndarray,
    raw_volume: np.ndarray,
    channel_mapping: Dict[str, int],
    min_voxels: Optional[int] = 500,
    max_voxels: Optional[int] = 2000,
    min_dapi_intensity: float = 10.0,
    min_2d_area: Optional[int] = 30,
    max_2d_area: Optional[int] = 600,
    min_z_slices: int = 3,
    min_nonzero_dapi_fraction: float = 0.05,
    auto_if_none: bool = True,
    adaptive_method: str = "MAD",
    mad_k: float = 3.5,
    iqr_whisker: float = 1.5,
) -> np.ndarray:
    filtered = unified_stack.copy().astype(unified_stack.dtype)
    labels = np.unique(unified_stack)
    labels = labels[labels > 0]
    if labels.size == 0:
        return filtered
    nuc_idx = int(channel_mapping['nuclear'])

    vox = np.array([_label_voxel_count(unified_stack, l) for l in labels], dtype=float)
    a2d = np.array([_max_2d_area(unified_stack, l) for l in labels], dtype=float)

    if auto_if_none and (min_voxels is None or max_voxels is None):
        lo, hi = _compute_adaptive_bounds(vox, method=adaptive_method, k=mad_k, whisker=iqr_whisker)
        if min_voxels is None: min_voxels = lo
        if max_voxels is None: max_voxels = hi

    if auto_if_none and (min_2d_area is None or max_2d_area is None):
        lo, hi = _compute_adaptive_bounds(a2d, method=adaptive_method, k=mad_k, whisker=iqr_whisker)
        if min_2d_area is None: min_2d_area = lo
        if max_2d_area is None: max_2d_area = hi

    for lbl in labels:
        z_occ = _z_occupancy(unified_stack, lbl)
        if z_occ < int(min_z_slices):
            filtered[filtered == lbl] = 0
            continue

        voxels = _label_voxel_count(unified_stack, lbl)
        if ((min_voxels is not None and voxels < int(min_voxels)) or
            (max_voxels is not None and voxels > int(max_voxels))):
            filtered[filtered == lbl] = 0
            continue

        a2d_lbl = _max_2d_area(unified_stack, lbl)
        if ((min_2d_area is not None and a2d_lbl < int(min_2d_area)) or
            (max_2d_area is not None and a2d_lbl > int(max_2d_area))):
            filtered[filtered == lbl] = 0
            continue

        mean_dapi, frac_nz = _dapi_stats_for_label(unified_stack, raw_volume, nuc_idx, lbl)
        if mean_dapi < float(min_dapi_intensity):
            filtered[filtered == lbl] = 0
            continue
        if frac_nz < float(min_nonzero_dapi_fraction):
            filtered[filtered == lbl] = 0
            continue

    return filtered


def filter_labels_by_adaptive_outliers(
    unified_stack: np.ndarray,
    raw_volume: np.ndarray,
    channel_mapping: Dict[str, int],
    min_z_slices: int = 3,
    min_dapi_intensity: float = 10.0,
    min_nonzero_dapi_fraction: float = 0.05,
    adaptive_method: str = "MAD",
    mad_k: float = 3.5,
    iqr_whisker: float = 1.5,
) -> np.ndarray:
    return filter_3d_labels_by_size_and_intensity(
        unified_stack=unified_stack,
        raw_volume=raw_volume,
        channel_mapping=channel_mapping,
        min_voxels=None,
        max_voxels=None,
        min_dapi_intensity=min_dapi_intensity,
        min_2d_area=None,
        max_2d_area=None,
        min_z_slices=min_z_slices,
        min_nonzero_dapi_fraction=min_nonzero_dapi_fraction,
        auto_if_none=True,
        adaptive_method=adaptive_method,
        mad_k=mad_k,
        iqr_whisker=iqr_whisker,
    )


# -----------------------------------------------------------------------------
# Distributions & plots (for interactive threshold tuning)
# -----------------------------------------------------------------------------
@dataclass
class QCDists:
    voxel_counts: np.ndarray
    max_2d_areas: np.ndarray
    z_occupancies: np.ndarray
    mean_dapi: np.ndarray
    frac_nz_dapi: np.ndarray
    labels: np.ndarray


def compute_qc_distributions(
    unified_stack: np.ndarray,
    raw_volume: np.ndarray,
    channel_mapping: Dict[str, int]
) -> QCDists:
    labels = np.unique(unified_stack)
    labels = labels[labels > 0]
    nuc_idx = int(channel_mapping['nuclear'])

    vox = []
    a2d = []
    zocc = []
    mdapi = []
    fdapi = []

    for lbl in labels:
        vox.append(_label_voxel_count(unified_stack, lbl))
        a2d.append(_max_2d_area(unified_stack, lbl))
        zocc.append(_z_occupancy(unified_stack, lbl))
        m, f = _dapi_stats_for_label(unified_stack, raw_volume, nuc_idx, lbl)
        mdapi.append(m)
        fdapi.append(f)

    return QCDists(
        voxel_counts=np.asarray(vox, dtype=float),
        max_2d_areas=np.asarray(a2d, dtype=float),
        z_occupancies=np.asarray(zocc, dtype=float),
        mean_dapi=np.asarray(mdapi, dtype=float),
        frac_nz_dapi=np.asarray(fdapi, dtype=float),
        labels=np.asarray(labels, dtype=int)
    )


def plot_label_size_histogram(unified_stack: np.ndarray, nbins: int = 50):
    labels = np.unique(unified_stack); labels = labels[labels > 0]
    sizes = [_label_voxel_count(unified_stack, lbl) for lbl in labels]
    plt.figure(figsize=(6, 4))
    plt.hist(sizes, bins=nbins, edgecolor="black")
    plt.xlabel("Voxel Count (3D)"); plt.ylabel("Frequency")
    plt.title("Distribution of 3D Label Sizes")
    plt.tight_layout(); plt.show()


def plot_2d_pixel_size_histogram(unified_stack: np.ndarray, nbins: int = 50):
    labels = np.unique(unified_stack); labels = labels[labels > 0]
    areas = [_max_2d_area(unified_stack, lbl) for lbl in labels]
    plt.figure(figsize=(6, 4))
    plt.hist(areas, bins=nbins, edgecolor="black")
    plt.xlabel("Max 2D Pixel Area per Label"); plt.ylabel("Frequency")
    plt.title("Distribution of Max 2D Pixel Areas")
    plt.tight_layout(); plt.show()


def plot_z_occupancy_histogram(unified_stack: np.ndarray, nbins: int = 30):
    labels = np.unique(unified_stack); labels = labels[labels > 0]
    zocc = [_z_occupancy(unified_stack, lbl) for lbl in labels]
    plt.figure(figsize=(6, 4))
    plt.hist(zocc, bins=nbins, edgecolor="black")
    plt.xlabel("# Z-slices with label present"); plt.ylabel("Frequency")
    plt.title("Distribution of Z-occupancy")
    plt.tight_layout(); plt.show()


def plot_dapi_intensity_histogram(
    unified_stack: np.ndarray,
    raw_volume: np.ndarray,
    channel_mapping: Dict[str, int],
    nbins: int = 50
):
    labels = np.unique(unified_stack); labels = labels[labels > 0]
    nuc_idx = int(channel_mapping['nuclear'])
    means = [_dapi_stats_for_label(unified_stack, raw_volume, nuc_idx, lbl)[0] for lbl in labels]
    plt.figure(figsize=(6, 4))
    plt.hist(means, bins=nbins, edgecolor="black")
    plt.xlabel("Mean DAPI intensity (a.u.)"); plt.ylabel("Frequency")
    plt.title("Distribution of Mean DAPI Intensities")
    plt.tight_layout(); plt.show()


# -----------------------------------------------------------------------------
# Convenience wrapper: run strict QC and write report (+ kept labels TIFF)
# -----------------------------------------------------------------------------
def apply_and_save_strict_qc(
    unified_stack: np.ndarray,
    raw_multichannel: np.ndarray,
    channel_mapping: Dict[str, int],
    out_dir: str,
    stardist2d_model: Optional[StarDist2D] = None,
    params: Optional[QCParams] = None,
    save_kept_tiff: bool = True,
    kept_tiff_name: str = "segmentation_final_qc.tif",
    csv_name: str = "qc_report.csv",
):
    """Utility for batch scripts: runs strict QC, saves CSV (and kept labels TIFF)."""
    from tifffile import imwrite
    os.makedirs(out_dir, exist_ok=True)
    qc_rows, kept_ids, kept_labels = run_strict_qc(
        unified_stack=unified_stack,
        raw_multichannel=raw_multichannel,
        channel_mapping=channel_mapping,
        stardist2d_model=stardist2d_model,
        params=params or QCParams.relaxed(),
    )
    save_qc_report(qc_rows, os.path.join(out_dir, csv_name))
    if save_kept_tiff:
        imwrite(os.path.join(out_dir, kept_tiff_name), kept_labels.astype(np.uint16))
    return qc_rows, kept_ids, kept_labels


if __name__ == "__main__":
    pass