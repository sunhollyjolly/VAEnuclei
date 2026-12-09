from __future__ import annotations

import os, re, math, json, warnings, tempfile
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.interpolate import interp1d
from scipy.stats.mstats import kurtosis
from scipy.stats import skew
import tifffile as tiff

from skimage import morphology
from skimage.measure import (
    regionprops_table,
    regionprops,
    marching_cubes,
    mesh_surface_area,
)

# -----------------------
# Optional: NMCO (chrometrics)
# -----------------------
try:
    from nmco.utils.run_nuclear_feature_extraction import run_nuclear_chromatin_feat_ext  # type: ignore
    _NMCO_AVAILABLE = True
    _NMCO_IMPORT_ERROR = None
except Exception as exc:
    run_nuclear_chromatin_feat_ext = None  # type: ignore
    _NMCO_AVAILABLE = False
    _NMCO_IMPORT_ERROR = exc


def _install_nmco_compatibility_shims() -> None:
    """Keep the pinned legacy NMCO release working with current dependencies."""
    if not _NMCO_AVAILABLE:
        return

    # NMCO 0.1 still calls DataFrame.append(), removed in pandas 2.0.
    if not hasattr(pd.DataFrame, "append"):
        def _dataframe_append(
            self,
            other,
            ignore_index: bool = False,
            verify_integrity: bool = False,
            sort: bool = False,
        ):
            if isinstance(other, dict):
                other = pd.DataFrame([other])
            elif isinstance(other, pd.Series):
                other = other.to_frame().T
            return pd.concat(
                [self, other],
                ignore_index=ignore_index,
                verify_integrity=verify_integrity,
                sort=sort,
            )

        pd.DataFrame.append = _dataframe_append  # type: ignore[attr-defined]

    # NMCO 0.1 expects scipy.stats.mode(...)[0][0]. New SciPy returns a
    # scalar for axis=None, so the second index raises
    # "invalid index to scalar variable". Replace only NMCO's affected
    # helper while preserving its feature names and calculations.
    from nmco.nuclear_features import int_dist_features as nmco_int_dist  # type: ignore

    current = nmco_int_dist.intensity_histogram_measures
    if getattr(current, "_vaenuclei_scipy_mode_compat", False):
        return

    def _intensity_histogram_measures(regionmask: np.ndarray, intensity: np.ndarray):
        values = intensity[regionmask]
        mode_result = nmco_int_dist.stats.mode(
            values,
            axis=None,
            keepdims=False,
        )
        mode_array = np.asarray(mode_result.mode)
        mode_value = mode_array.item() if mode_array.size == 1 else mode_array.reshape(-1)[0]

        feat = {
            "int_min": np.percentile(values, 0),
            "int_d25": np.percentile(values, 25),
            "int_median": np.percentile(values, 50),
            "int_d75": np.percentile(values, 75),
            "int_max": np.percentile(values, 100),
            "int_mean": np.mean(values),
            "int_mode": mode_value,
            "int_sd": np.std(values),
            "kurtosis": float(nmco_int_dist.kurtosis(values.ravel())),
            "skewness": float(nmco_int_dist.skew(values.ravel())),
            "entropy": nmco_int_dist.shannon_entropy(intensity * regionmask),
        }
        return feat

    _intensity_histogram_measures._vaenuclei_scipy_mode_compat = True  # type: ignore[attr-defined]
    nmco_int_dist.intensity_histogram_measures = _intensity_histogram_measures


_install_nmco_compatibility_shims()


# =========================
# Parameters & small utils
# =========================
@dataclass
class ChromarkParams:
    # ---- surface marker logic ----
    # Default now means: discover all channels whose names start with CD.
    # Examples: CD3, CD4, CD8, CD14, CD19, CD25, CD41, CD69, etc.
    surface_markers: Tuple[str, ...] = ("CD*",)

    # Surface-marker signal band.
    # ring_px_2d: outside-nucleus band thickness.
    # inner_ring_px_2d: optional inside-nucleus boundary band.
    #   0 = original outside-only behavior.
    #   1 is useful for CD41-like membrane signals when masks are slightly too large.
    ring_px_2d: int = 4
    inner_ring_px_2d: int = 0
    ring_vox_3d: int = 1
    outer_ring_px_2d: int = 6
    z_min_run_len: int = 4

    # Require at least N z-slices for a channel to be used.
    min_z_slices_per_channel: int = 3

    # GMM thresholding.
    # This is now actually used; no hidden global posterior cut.
    posterior_cut: float = 0.90
    use_log1p: bool = True
    topk_for_fit: int = 3
    median_smooth_z: int = 3

    # Z-consistency / quality rules.
    coverage_frac_min: float = 0.30
    ring_border_max_frac: float = 0.20

    # GMM fallback behavior when too few positive values exist.
    # No floor/cap is used.
    gmm_min_n: int = 5
    gmm_fallback_quantile: float = 0.90

    min_size_vox: int = 200
    rdp_bins: int = 10
    voxel_size: Tuple[float, float, float] = (1, 1, 1)
    ring_for_rel: bool = True
    use_nmco: bool = True
    nmco_mode: str = "max"
    nmco_prefix: str = "nmco__"


def _sorted_by_z(files: List[str]) -> List[str]:
    def znum(p):
        m = re.search(r"_(\d+)\.tif$", os.path.basename(p))
        return int(m.group(1)) if m else 0
    return sorted(files, key=znum)


def _read_stack(paths: List[str]) -> np.ndarray:
    return np.stack([tiff.imread(p) for p in _sorted_by_z(paths)], axis=0).astype(np.float32)


def _collect_cell_dirs(root: str) -> List[str]:
    out = []
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isdir(p) and d.startswith("cell_"):
            out.append(p)
    return sorted(out, key=lambda x: int(os.path.basename(x).split("_")[-1]))


def _middle_z(Z: int) -> int:
    return Z // 2


def _longest_run(b: np.ndarray) -> int:
    best = cur = 0
    for v in b.astype(bool):
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def _median_filter1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or x.size == 0:
        return x.copy()
    k = int(max(1, k | 1))  # make odd
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(xp)
    for i in range(pad, len(xp) - pad):
        out[i] = np.median(xp[i - pad:i + pad + 1])
    return out[pad:-pad]


# ==============================
# Chromark-style core functions
# ==============================
def get_selem_z_xy_resolution(k: int = 5):
    selem = np.zeros([2 * k + 1, 2 * k + 1])
    selem[k, :] = 1
    selem[:, k] = 1
    selem_2 = np.zeros([2 * k + 1, 2 * k + 1])
    selem_2[k, k] = 1
    selem = np.stack([selem_2, selem, selem_2], axis=0)
    return selem


def describe_image_intensities(image: np.ndarray, description: str, mask: np.ndarray):
    """
    Robust intensity summary inside mask.
    - Works for 2D or 3D.
    - Handles empty mask.
    - Computes kurtosis/skew on finite unmasked values only.
    """
    m = mask.astype(bool)
    volume = int(np.sum(m))
    if volume == 0:
        return {
            f"rel_{description}_int": np.nan,
            f"min_{description}_int": np.nan,
            f"max_{description}_int": np.nan,
            f"mean_{description}_int": np.nan,
            f"std_{description}_int": np.nan,
            f"q25_{description}_int": np.nan,
            f"q75_{description}_int": np.nan,
            f"median_{description}_int": np.nan,
            f"kurtosis_{description}_int": np.nan,
            f"skewness_{description}_int": np.nan,
        }

    vals = image[m].astype(np.float64, copy=False)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            f"rel_{description}_int": np.nan,
            f"min_{description}_int": np.nan,
            f"max_{description}_int": np.nan,
            f"mean_{description}_int": np.nan,
            f"std_{description}_int": np.nan,
            f"q25_{description}_int": np.nan,
            f"q75_{description}_int": np.nan,
            f"median_{description}_int": np.nan,
            f"kurtosis_{description}_int": np.nan,
            f"skewness_{description}_int": np.nan,
        }

    rel_mean = float(np.mean(vals))

    try:
        k = float(kurtosis(vals))
    except Exception:
        k = np.nan
    try:
        s = float(skew(vals))
    except Exception:
        s = np.nan

    return {
        f"rel_{description}_int": rel_mean,
        f"min_{description}_int": float(np.min(vals)),
        f"max_{description}_int": float(np.max(vals)),
        f"mean_{description}_int": float(np.mean(vals)),
        f"std_{description}_int": float(np.std(vals)),
        f"q25_{description}_int": float(np.percentile(vals, 25)),
        f"q75_{description}_int": float(np.percentile(vals, 75)),
        f"median_{description}_int": float(np.median(vals)),
        f"kurtosis_{description}_int": k,
        f"skewness_{description}_int": s,
    }


def get_radial_profile_masks(mask, selem=None, max_steps: Optional[int] = None):
    """
    Build successive erosions until empty or max_steps.
    Works for 2D or 3D masks.
    """
    m = np.array(mask, dtype=bool)
    if selem is None:
        selem = get_selem_z_xy_resolution(k=5)

    if max_steps is None:
        if m.ndim == 2:
            max_steps = int(min(m.shape))
        else:
            max_steps = int(min(m.shape[-2], m.shape[-1]))

    masks = [m]
    cur = m
    for _ in range(int(max_steps)):
        nxt = ndi.binary_erosion(cur, structure=selem)
        masks.append(nxt)
        if not np.any(nxt):
            break
        cur = nxt
    return masks


def get_radial_distribution(image, object_mask, bins=10, selem=None):
    """
    Radial distribution profile for one object mask.
    Returns length=bins array.
    Safe when mask is empty.
    """
    om = np.array(object_mask, dtype=bool)
    if not np.any(om):
        return np.zeros(int(bins), dtype=float)

    props = regionprops(np.uint8(om), intensity_image=np.asarray(image))
    if not props:
        return np.zeros(int(bins), dtype=float)

    rp = props[0]
    sliced_mask = rp.image.astype(bool)
    sliced_image = rp.intensity_image.astype(np.float32, copy=False)

    rp_masks = get_radial_profile_masks(sliced_mask, selem=selem)
    rdp = [float(np.sum(sliced_image * m.astype(np.uint8))) for m in rp_masks]

    zpos = (rdp.index(0.0) + 1) if (0.0 in rdp) else len(rdp)
    rdp = np.array(rdp[:zpos], dtype=float)

    if rdp.size == 0:
        return np.zeros(int(bins), dtype=float)

    total = float(rdp[0]) if rdp[0] != 0 else 1.0
    rdp = rdp / total
    rdp = rdp[::-1]

    radii = np.linspace(0, float(bins), num=rdp.size)
    radii_new = np.linspace(0, float(bins), num=int(bins))
    spl = interp1d(radii, rdp, kind="linear", fill_value="extrapolate")
    return spl(radii_new).astype(float)


def get_chromatin_features_3d(
    dapi_image: np.ndarray,
    nucleus_mask: np.ndarray,
    k: float = 1.5,
    bins: int = 10,
    selem=None,
    compute_rdp: bool = True,
):
    nm = np.array(nucleus_mask, dtype=bool)
    if not np.any(nm):
        features = {
            "rel_hc_volume": np.nan,
            "rel_ec_volume": np.nan,
            "hc_ec_ratio_3d": np.nan,
            "nuclear_mean_int": np.nan,
            "nuclear_std_int": np.nan,
        }
        if compute_rdp:
            for i in range(int(bins)):
                features[f"rdp_{i}"] = np.nan
        return features

    masked = np.ma.array(dapi_image, mask=~nm)
    hc_thr = float(masked.mean() + k * masked.std())
    hc_mask = masked > hc_thr
    ec_mask = masked <= hc_thr

    hc_vol = int(hc_mask.astype(np.int8).sum())
    ec_vol = int(ec_mask.sum())
    total = hc_vol + ec_vol if (hc_vol + ec_vol) > 0 else 1

    features = {
        "rel_hc_volume": hc_vol / total,
        "rel_ec_volume": ec_vol / total,
        "hc_ec_ratio_3d": hc_vol / max(1, ec_vol),
        "nuclear_mean_int": float(masked.mean()),
        "nuclear_std_int": float(masked.std()),
    }
    if compute_rdp:
        rdps = get_radial_distribution(dapi_image, nm, bins=bins, selem=selem)
        for i, v in enumerate(rdps):
            features[f"rdp_{i}"] = float(v)
    return features


def compute_all_morphological_chromatin_features_3d(
    dapi_image: np.ndarray,
    nucleus_mask: np.ndarray,
    bins: int = 10,
    selem=None,
    compute_rdp: bool = True,
):
    morph_props = [
        "convex_image",
        "equivalent_diameter",
        "extent",
        "major_axis_length",
        "minor_axis_length",
        "solidity",
    ]
    morph = regionprops_table(
        np.uint8(nucleus_mask),
        dapi_image,
        properties=morph_props,
        separator="_",
    )
    morph = {k: v[0] for k, v in morph.items()}

    rename_map = {
        "equivalent_diameter": "equivalent_diameter_3d",
        "extent": "extent_3d",
        "major_axis_length": "major_axis_length_3d",
        "minor_axis_length": "minor_axis_length_3d",
        "solidity": "solidity_3d",
    }
    for old, new in rename_map.items():
        if old in morph:
            morph[new] = morph.pop(old)

    morph["nuclear_volume"] = int(np.sum(nucleus_mask))
    morph["convex_hull_vol"] = int(np.sum(morph["convex_image"]))
    morph["concavity_3d"] = (
        morph["convex_hull_vol"] - morph["nuclear_volume"]
    ) / max(1, morph["convex_hull_vol"])
    del morph["convex_image"]

    try:
        verts, faces, _, _ = marching_cubes(nucleus_mask.astype(np.uint8), level=0.0)
        morph["surface_area"] = float(mesh_surface_area(verts, faces))
    except Exception:
        morph["surface_area"] = np.nan

    chrom = get_chromatin_features_3d(
        dapi_image,
        nucleus_mask,
        bins=bins,
        selem=selem,
        compute_rdp=compute_rdp,
    )
    return dict(**morph, **chrom)


# ==========================
# Ring helpers
# ==========================
def _ring_mask_3d(nuc: np.ndarray, vox: int) -> np.ndarray:
    selem = get_selem_z_xy_resolution(k=5)
    if vox <= 0:
        return np.zeros_like(nuc, dtype=bool)
    dil = nuc.copy()
    for _ in range(vox):
        dil = ndi.binary_dilation(dil, structure=selem)
    return np.logical_and(dil, ~nuc)


def _ring_mask_2d(mask2d: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return np.zeros_like(mask2d, dtype=bool)
    selem2d = morphology.disk(r)
    return np.logical_and(
        morphology.dilation(mask2d.astype(bool), selem2d),
        ~mask2d.astype(bool),
    )


def _inner_ring_mask_2d(mask2d: np.ndarray, r: int) -> np.ndarray:
    """
    Thin shell just inside the nuclear mask boundary.
    This helps when surface-marker signal slightly overlaps the nuclear mask edge.
    """
    m = mask2d.astype(bool)

    if r <= 0 or not np.any(m):
        return np.zeros_like(m, dtype=bool)

    selem2d = morphology.disk(r)
    eroded = morphology.erosion(m, selem2d)
    return np.logical_and(m, ~eroded)


def _surface_band_mask_2d(mask2d: np.ndarray, outer_px: int, inner_px: int = 0) -> np.ndarray:
    """
    Surface-marker band.

    outer_px:
        Outside-nucleus ring thickness.

    inner_px:
        Inside-nucleus boundary thickness.
        inner_px=0 reproduces old outside-only behavior.
    """
    outer_shell = _ring_mask_2d(mask2d, outer_px)

    if inner_px <= 0:
        return outer_shell

    inner_shell = _inner_ring_mask_2d(mask2d, inner_px)
    return np.logical_or(outer_shell, inner_shell)


def _outer_ring_mask_2d(mask2d: np.ndarray, r: int, outer_r: int) -> np.ndarray:
    if outer_r <= 0:
        return np.zeros_like(mask2d, dtype=bool)
    selem2d = morphology.disk(r + outer_r)
    selem2d_inner = morphology.disk(r)
    dil_outer = morphology.dilation(mask2d.astype(bool), selem2d)
    dil_inner = morphology.dilation(mask2d.astype(bool), selem2d_inner)
    return np.logical_and(dil_outer, ~dil_inner)


def _ring_border_fraction(mask2d_ring: np.ndarray) -> float:
    if mask2d_ring.sum() == 0:
        return 1.0
    h, w = mask2d_ring.shape
    border = np.zeros_like(mask2d_ring, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    touches = np.logical_and(mask2d_ring, border).sum()
    return float(touches) / float(mask2d_ring.sum())


# =========================
# Robust thresholding without sklearn
# =========================
def _two_gaussian_em(X: np.ndarray, max_iter: int = 100) -> Tuple[float, float, float, float, float]:
    X = X.ravel().astype(float)
    N = X.size
    if N < 5:
        m = float(np.mean(X)) if N else 0.0
        s = float(np.std(X)) if N else 1.0
        return (m, s, 0.5, m + 1e-3, s)

    q33, q66 = np.quantile(X, [0.33, 0.66])
    mu1, mu2 = float(min(q33, q66)), float(max(q33, q66))
    if abs(mu1 - mu2) < 1e-6:
        mu1, mu2 = float(np.min(X)), float(np.max(X))
    pi1 = 0.5
    s1 = s2 = float(np.std(X) + 1e-6)

    def _pdf(xv, m, s):
        s = max(s, 1e-6)
        return np.exp(-0.5 * ((xv - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))

    last_ll = -np.inf
    for _ in range(max_iter):
        p1 = pi1 * _pdf(X, mu1, s1)
        p2 = (1.0 - pi1) * _pdf(X, mu2, s2)
        denom = p1 + p2 + 1e-18
        r1 = p1 / denom
        r2 = 1.0 - r1

        N1 = np.sum(r1)
        N2 = N - N1
        if N1 < 1e-6 or N2 < 1e-6:
            break

        mu1 = float(np.sum(r1 * X) / (N1 + 1e-12))
        mu2 = float(np.sum(r2 * X) / (N2 + 1e-12))
        s1 = float(np.sqrt(np.sum(r1 * (X - mu1) ** 2) / (N1 + 1e-12)) + 1e-6)
        s2 = float(np.sqrt(np.sum(r2 * (X - mu2) ** 2) / (N2 + 1e-12)) + 1e-6)
        pi1 = float(N1 / (N + 1e-12))

        ll = float(np.sum(np.log(denom + 1e-18)))
        if abs(ll - last_ll) < 1e-6:
            break
        last_ll = ll

    return (mu1, s1, pi1, mu2, s2)


def _gmm_threshold(
    x: np.ndarray,
    use_log1p: bool = True,
    posterior_cut: float = 0.90,
    min_n: int = 5,
    fallback_quantile: float = 0.90,
) -> Tuple[float, str]:
    """
    Threshold for per-cell marker score.

    Changes from the previous implementation:
      - No hard-coded cap=0.18.
      - No floor.
      - No min(thr_em, thr_robust).
      - Uses posterior_cut passed from ChromarkParams.
      - Falls back to a quantile only when GMM cannot be fit or no posterior crossing exists.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if x.size == 0:
        return np.nan, "none"

    posterior_cut = float(posterior_cut)
    if not (0.0 < posterior_cut < 1.0):
        raise ValueError(f"posterior_cut must be between 0 and 1, got {posterior_cut}")

    fallback_quantile = float(fallback_quantile)
    if not (0.0 < fallback_quantile < 1.0):
        raise ValueError(f"fallback_quantile must be between 0 and 1, got {fallback_quantile}")

    eps = 1e-6
    x_pos = x[x > eps]

    if x_pos.size < int(min_n):
        x_nonneg = x[x >= 0]
        if x_nonneg.size == 0:
            return np.nan, "none"

        thr = float(np.quantile(x_nonneg, fallback_quantile))
        return thr, "fallback_quantile"

    X = np.log1p(x_pos) if use_log1p else x_pos

    mu1, s1, pi1, mu2, s2 = _two_gaussian_em(X)

    if mu1 >= mu2:
        hi_mu, hi_s, hi_pi = mu1, s1, pi1
        lo_mu, lo_s, lo_pi = mu2, s2, 1.0 - pi1
    else:
        hi_mu, hi_s, hi_pi = mu2, s2, 1.0 - pi1
        lo_mu, lo_s, lo_pi = mu1, s1, pi1

    grid = np.linspace(float(np.min(X)), float(np.max(X)), 512)

    def _n(m, s, xv):
        s = max(float(s), 1e-6)
        return np.exp(-0.5 * ((xv - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

    num_hi = hi_pi * _n(hi_mu, hi_s, grid)
    num_lo = lo_pi * _n(lo_mu, lo_s, grid)
    post_hi = num_hi / (num_hi + num_lo + 1e-18)

    eligible = np.where(post_hi >= posterior_cut)[0]

    if eligible.size == 0:
        thr = float(np.quantile(x_pos, fallback_quantile))
        return thr, "fallback_no_posterior_crossing"

    thr_X = float(grid[int(eligible[0])])
    thr = float(np.expm1(thr_X)) if use_log1p else thr_X

    return float(thr), "gmm"


# =========================
# Surface marker enrichment per z
# =========================
def _surface_enrichment_series(
    marker_z: np.ndarray,
    dapi_z: np.ndarray,
    nuc_z: np.ndarray,
    ring_px: int,
    outer_px: int,
    median_k: int,
    inner_px: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Z, H, W = marker_z.shape
    E = np.full(Z, np.nan, dtype=float)
    C = np.full(Z, np.nan, dtype=float)
    B = np.full(Z, np.nan, dtype=float)
    eps = 1e-9

    for z in range(Z):
        nuc = nuc_z[z] > 0
        if not np.any(nuc):
            continue

        outer_signal_ring = _ring_mask_2d(nuc, ring_px)
        ring = _surface_band_mask_2d(nuc, outer_px=ring_px, inner_px=inner_px)
        outer = _outer_ring_mask_2d(nuc, ring_px, outer_px)

        if ring.sum() == 0 or outer.sum() == 0:
            continue

        ring_vals = marker_z[z][ring]
        outer_vals = marker_z[z][outer]
        nuc_vals = dapi_z[z][nuc]

        outer_med = float(np.median(outer_vals))
        mad = float(np.median(np.abs(outer_vals - outer_med))) + eps
        thr_bg = outer_med + 3.0 * mad

        E[z] = (float(np.mean(ring_vals)) - outer_med) / (float(np.median(nuc_vals)) + eps)
        C[z] = float(np.mean(ring_vals > thr_bg))

        # Border artifact is better checked on the outside ring only.
        B[z] = _ring_border_fraction(outer_signal_ring)

    E = _median_filter1d(E, median_k)
    return E, C, B


# =========================
# IO helpers
# =========================
def _assemble_label_stack_from_masks(masks_cell_dir: str) -> np.ndarray:
    files = [
        os.path.join(masks_cell_dir, f)
        for f in os.listdir(masks_cell_dir)
        if f.endswith(".tif") and ("nuclear_mask" in f.lower() or "mask" in f.lower())
    ]
    if not files:
        raise RuntimeError(f"No mask TIFFs found in {masks_cell_dir}")
    return _read_stack(files) > 0


CHAN_SYNONYMS = {"nuclear": ["nuclear", "dapi", "dna"]}


def _channel_search_roots(raw_cell_dir: str) -> List[str]:
    parent = os.path.dirname(raw_cell_dir)
    proc_root = os.path.join(os.path.dirname(parent), "processed_single_channel")

    roots = [raw_cell_dir]

    proc_cell_dir = os.path.join(proc_root, os.path.basename(raw_cell_dir))
    if os.path.isdir(proc_cell_dir):
        roots.insert(0, proc_cell_dir)

    return roots


def _load_channel_stack(raw_cell_dir: str, cell_id: int, name: str) -> Optional[np.ndarray]:
    candidates = [name]
    if name.lower() in CHAN_SYNONYMS:
        candidates = CHAN_SYNONYMS[name.lower()]

    for root in _channel_search_roots(raw_cell_dir):
        if not os.path.isdir(root):
            continue

        flist = os.listdir(root)
        files = []

        for cand in candidates:
            pat = re.compile(
                rf"^{cell_id}_{re.escape(cand)}_(\d+)\.tif$",
                flags=re.IGNORECASE,
            )
            for fname in flist:
                if pat.match(fname):
                    files.append(os.path.join(root, fname))

        if files:
            return _read_stack(files)

    return None


def _load_first_available(raw_cell_dir: str, cell_id: int, names: List[str]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    for nm in names:
        stk = _load_channel_stack(raw_cell_dir, cell_id, nm)
        if stk is not None:
            return stk, nm
    return None, None


def _wildcard_to_regex(pattern: str) -> re.Pattern:
    escaped = re.escape(pattern).replace(r"\*", ".*")
    return re.compile(rf"^{escaped}$", flags=re.IGNORECASE)


def _discover_marker_channels(raw_cell_dir: str, cell_id: int, marker_specs: Tuple[str, ...]) -> List[str]:
    """
    Resolve marker specs into actual channel names for this cell.

    Example:
      surface_markers=("CD*",) discovers CD3, CD4, CD8, CD41, etc.
      surface_markers=("CD41",) uses CD41 only.

    File pattern expected:
      {cell_id}_{channel}_{z}.tif
    """
    exact_markers = []
    wildcard_specs = []

    for spec in marker_specs:
        spec = str(spec).strip()
        if not spec:
            continue
        if "*" in spec:
            wildcard_specs.append(spec)
        else:
            exact_markers.append(spec)

    discovered = []

    # Exact markers first, preserving user order.
    for m in exact_markers:
        discovered.append(m)

    if not wildcard_specs:
        # de-duplicate case-insensitively
        out = []
        seen = set()
        for m in discovered:
            key = m.lower()
            if key not in seen:
                out.append(m)
                seen.add(key)
        return out

    wildcard_res = [_wildcard_to_regex(spec) for spec in wildcard_specs]

    excluded = {
        "nuclear",
        "dapi",
        "dna",
        "h3k27ac",
        "h3k9me3",
    }

    file_pat = re.compile(
        rf"^{cell_id}_(?P<channel>.+)_(?P<z>\d+)\.tif$",
        flags=re.IGNORECASE,
    )

    for root in _channel_search_roots(raw_cell_dir):
        if not os.path.isdir(root):
            continue

        for fname in os.listdir(root):
            m = file_pat.match(fname)
            if not m:
                continue

            channel = m.group("channel")
            cl = channel.lower()

            if cl in excluded:
                continue

            if any(rx.match(channel) for rx in wildcard_res):
                discovered.append(channel)

    def natural_key(s: str):
        m = re.match(r"([A-Za-z]+)(\d+)(.*)", s)
        if m:
            return (m.group(1).lower(), int(m.group(2)), m.group(3).lower())
        return (s.lower(), -1, "")

    out = []
    seen = set()
    for m in sorted(discovered, key=natural_key):
        key = m.lower()
        if key not in seen:
            out.append(m)
            seen.add(key)

    return out


def _area_features_above_thr(
    img: np.ndarray,
    mask: np.ndarray,
    prefix: str,
    k_mad: float = 3.0,
) -> Dict[str, float]:
    """
    Robust high-signal area/volume features inside mask.

    Threshold = median(masked) + k_mad * MAD(masked)
    """
    m = mask.astype(bool)
    if img.shape != m.shape:
        raise ValueError(f"shape mismatch img{img.shape} vs mask{m.shape}")

    vals = img[m].astype(np.float32, copy=False)
    if vals.size == 0 or not np.any(np.isfinite(vals)):
        return {
            f"{prefix}__thr_med_kmad": np.nan,
            f"{prefix}__hi_frac": np.nan,
            f"{prefix}__hi_count": np.nan,
            f"{prefix}__hi_mean": np.nan,
            f"{prefix}__mask_count": float(np.sum(m)),
        }

    vals = vals[np.isfinite(vals)]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-9
    thr = med + float(k_mad) * mad

    hi = vals > thr
    hi_count = int(np.sum(hi))
    hi_frac = float(hi_count / max(1, vals.size))
    hi_mean = float(np.mean(vals[hi])) if hi_count > 0 else np.nan

    return {
        f"{prefix}__thr_med_kmad": float(thr),
        f"{prefix}__hi_frac": hi_frac,
        f"{prefix}__hi_count": float(hi_count),
        f"{prefix}__hi_mean": hi_mean,
        f"{prefix}__mask_count": float(vals.size),
    }


def _extract_nmco_features_2d(raw2d: np.ndarray, lab2d: np.ndarray, prefix: str) -> Dict[str, float]:
    """
    NMCO features for a single cell ROI.
    Label image is binary {0,1}.
    """
    if not _NMCO_AVAILABLE or run_nuclear_chromatin_feat_ext is None:
        return {}

    lab2d = lab2d.astype(np.uint16, copy=False)
    if np.max(lab2d) == 0:
        return {}

    with tempfile.TemporaryDirectory() as td:
        raw_path = os.path.join(td, "raw.tif")
        lab_path = os.path.join(td, "labels.tif")
        tiff.imwrite(raw_path, raw2d.astype(np.float32, copy=False))
        tiff.imwrite(lab_path, lab2d)

        out = run_nuclear_chromatin_feat_ext(
            raw_path,
            lab_path,
            td,
            normalize=True,
            save_output=False,
        )

        if isinstance(out, pd.DataFrame):
            df = out.copy()
            if "label" in df.columns:
                nonzero = df[df["label"].astype(int) > 0]
                row = nonzero.iloc[0] if len(nonzero) else df.iloc[0]
            else:
                row = df.iloc[0]

            d = row.to_dict()
            d.pop("label", None)

            return {
                f"{prefix}{k}": (float(v) if np.isfinite(v) else np.nan)
                for k, v in d.items()
                if isinstance(v, (int, float, np.floating, np.integer))
            }

        if isinstance(out, dict):
            flat = {}
            for k, v in out.items():
                if isinstance(v, (int, float, np.floating, np.integer)):
                    flat[f"{prefix}{k}"] = float(v) if np.isfinite(v) else np.nan
            return flat

    return {}


# =========================
# Per-cell extraction
# =========================
def extract_features_for_cell(
    cell_id: int,
    masks_cell_dir: str,
    raw_cell_dir: str,
    params: ChromarkParams,
) -> Tuple[pd.Series, Dict[str, Dict[str, np.ndarray]]]:
    """
    Returns:
      row: pd.Series, includes label
      surface_series: marker -> {'E', 'cov', 'border'} used later for boolean calls
    """
    mask_z = _assemble_label_stack_from_masks(masks_cell_dir)
    Z = mask_z.shape[0]
    mid = _middle_z(Z)

    dapi, _ = _load_first_available(raw_cell_dir, cell_id, ["nuclear", "DAPI", "dna"])
    if dapi is None:
        raise RuntimeError(f"Missing nuclear/DAPI stack for cell {cell_id}")

    epi_stacks: Dict[str, np.ndarray] = {}
    for epi in ("H3K27Ac", "H3K9me3"):
        stk = _load_channel_stack(raw_cell_dir, cell_id, epi)
        if stk is not None:
            epi_stacks[epi.lower()] = stk

    mask_z = morphology.remove_small_objects(mask_z.astype(bool), min_size=params.min_size_vox)

    m3d = compute_all_morphological_chromatin_features_3d(
        dapi_image=dapi,
        nucleus_mask=mask_z,
        bins=params.rdp_bins,
        selem=get_selem_z_xy_resolution(),
    )

    f_dna_3d = describe_image_intensities(dapi, "dna_3d", mask_z)

    dapi2d_max = dapi.max(axis=0)
    mask2d_max = mask_z.max(axis=0)
    dna2d_mean = float(np.mean(dapi2d_max[mask2d_max])) if np.any(mask2d_max) else np.nan
    dna3d_mean = float(f_dna_3d.get("mean_dna_3d_int", np.nan))

    f_nmco: Dict[str, float] = {}
    if params.use_nmco:
        if not _NMCO_AVAILABLE:
            raise RuntimeError("params.use_nmco=True but nmco is not importable in this environment.")

        if params.nmco_mode.lower() == "mid":
            raw2d = dapi[mid].astype(np.float32, copy=False)
            lab2d = (mask_z[mid] > 0).astype(np.uint16)
        else:
            raw2d = dapi2d_max.astype(np.float32, copy=False)
            lab2d = (mask2d_max > 0).astype(np.uint16)

        lab2d[lab2d > 0] = 1
        f_nmco = _extract_nmco_features_2d(raw2d, lab2d, prefix=params.nmco_prefix)

    f_epi_3d: Dict[str, float] = {}
    f_epi_2d: Dict[str, float] = {}
    f_epi_area_3d: Dict[str, float] = {}
    f_epi_area_2d: Dict[str, float] = {}

    for epi_tag, h3 in epi_stacks.items():
        f_epi_3d.update(describe_image_intensities(h3, f"{epi_tag}_3d", mask_z))
        f_epi_2d.update(describe_image_intensities(h3.max(axis=0), f"{epi_tag}_2d", mask2d_max))

        f_epi_area_3d.update(_area_features_above_thr(
            img=h3,
            mask=mask_z,
            prefix=f"{epi_tag}_3d_area",
            k_mad=3.0,
        ))

        h3_2d = h3.max(axis=0)
        f_epi_area_2d.update(_area_features_above_thr(
            img=h3_2d,
            mask=mask2d_max,
            prefix=f"{epi_tag}_2d_area",
            k_mad=3.0,
        ))

    surface_series: Dict[str, Dict[str, np.ndarray]] = {}
    marker_stacks: Dict[str, np.ndarray] = {}

    resolved_surface_markers = _discover_marker_channels(
        raw_cell_dir=raw_cell_dir,
        cell_id=cell_id,
        marker_specs=params.surface_markers,
    )

    for sm in resolved_surface_markers:
        stk = _load_channel_stack(raw_cell_dir, cell_id, sm)
        if stk is None:
            continue
        if stk.shape[0] < params.min_z_slices_per_channel:
            continue
        marker_stacks[sm] = stk

    nuc_mid = mask_z[mid]
    ring_mid = _surface_band_mask_2d(
        nuc_mid,
        outer_px=params.ring_px_2d,
        inner_px=params.inner_ring_px_2d,
    )

    surface_feats_all: Dict[str, float] = {}

    for sm, stk in marker_stacks.items():
        Z0 = min(stk.shape[0], dapi.shape[0], mask_z.shape[0])
        if Z0 < params.min_z_slices_per_channel:
            continue

        stk0 = stk[:Z0]
        dapi0 = dapi[:Z0]
        m0 = mask_z[:Z0]

        E, C, B = _surface_enrichment_series(
            marker_z=stk0,
            dapi_z=dapi0,
            nuc_z=m0,
            ring_px=params.ring_px_2d,
            outer_px=params.outer_ring_px_2d,
            median_k=params.median_smooth_z,
            inner_px=params.inner_ring_px_2d,
        )

        surface_series[sm] = {"E": E, "cov": C, "border": B}

        ring3d0 = _ring_mask_3d(m0, params.ring_vox_3d)

        sm_lower = sm.lower()

        feats_3d_ring = describe_image_intensities(stk0, f"{sm_lower}_ring_3d", ring3d0)
        feats_3d_in = describe_image_intensities(stk0, f"{sm_lower}_3d", m0)
        feats_2d_ring = describe_image_intensities(stk0.max(axis=0), f"{sm_lower}_ring_2d", ring_mid)
        feats_2d_in = describe_image_intensities(stk0.max(axis=0), f"{sm_lower}_2d", nuc_mid)

        if params.ring_for_rel:
            row_rel_2d = feats_2d_ring.get(f"mean_{sm_lower}_ring_2d_int", np.nan)
            row_rel_3d = feats_3d_ring.get(f"mean_{sm_lower}_ring_3d_int", np.nan)
        else:
            row_rel_2d = feats_2d_in.get(f"mean_{sm_lower}_2d_int", np.nan)
            row_rel_3d = feats_3d_in.get(f"mean_{sm_lower}_3d_int", np.nan)

        feats_surface = {}
        feats_surface.update(feats_2d_in)
        feats_surface.update(feats_2d_ring)
        feats_surface.update(feats_3d_in)
        feats_surface.update(feats_3d_ring)

        feats_surface[f"rel_{sm_lower}_2d_int"] = (
            float(row_rel_2d) / (dna2d_mean + 1e-9)
            if np.isfinite(row_rel_2d) and np.isfinite(dna2d_mean)
            else np.nan
        )
        feats_surface[f"rel_{sm_lower}_3d_int"] = (
            float(row_rel_3d) / (dna3d_mean + 1e-9)
            if np.isfinite(row_rel_3d) and np.isfinite(dna3d_mean)
            else np.nan
        )

        for k, v in list(feats_surface.items()):
            feats_surface[k] = float(v) if np.isfinite(v) else np.nan

        for k, v in feats_surface.items():
            if k.startswith("rel_"):
                surface_feats_all[k] = v
            else:
                surface_feats_all[f"{sm_lower}__{k}"] = v

    row = {"label": int(cell_id)}
    row.update(m3d)
    row.update(f_dna_3d)
    row.update(f_epi_area_2d)
    row.update(f_epi_area_3d)
    row.update(f_nmco)
    row.update(f_epi_2d)
    row.update(f_epi_3d)
    row.update(surface_feats_all)

    return pd.Series(row), surface_series


# =========================
# Boolean calling
# =========================
def _apply_z_consistency(
    E_z: np.ndarray,
    C_z: np.ndarray,
    B_z: np.ndarray,
    thr: float,
    params: ChromarkParams,
) -> bool:
    if not np.isfinite(thr):
        return False

    ok = (
        (E_z > thr)
        & (C_z >= params.coverage_frac_min)
        & np.isfinite(E_z)
        & np.isfinite(C_z)
    )

    mid = _middle_z(len(E_z))
    if np.isfinite(B_z[mid]) and B_z[mid] > params.ring_border_max_frac:
        return False

    return _longest_run(ok) >= params.z_min_run_len


def _to_label_int(x: Any) -> Optional[int]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x)
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else None


def _merge_nmco_csv_if_provided(feats: pd.DataFrame, nmco_features_path: Optional[str]) -> pd.DataFrame:
    """
    If user provides an external NMCO CSV: merge it label-aligned.
    External NMCO columns override overlaps except label.
    """
    if nmco_features_path is None:
        return feats
    if not os.path.exists(nmco_features_path):
        warnings.warn(f"nmco_features_path provided but does not exist: {nmco_features_path}")
        return feats

    nmco_df = pd.read_csv(nmco_features_path)
    nmco_df.columns = [str(c).strip() for c in nmco_df.columns]

    if "label" not in nmco_df.columns:
        nmco_df = nmco_df.rename_axis("label").reset_index()

    nmco_df["label"] = nmco_df["label"].apply(_to_label_int).astype("Int64")
    nmco_df = nmco_df.dropna(subset=["label"]).copy()
    nmco_df["label"] = nmco_df["label"].astype(int)

    feats = feats.copy()
    feats["label"] = feats["label"].astype(int)

    overlap_cols = [c for c in nmco_df.columns if c in feats.columns and c != "label"]
    chromark_only = feats.drop(columns=overlap_cols, errors="ignore")
    merged = nmco_df.merge(chromark_only, on="label", how="left")
    return merged


_EPI_MARKERS = ("h3k9me3", "h3k27ac")


def _surface_col_matches(c: str, marker_specs: Tuple[str, ...]) -> bool:
    cl = c.lower()

    for spec in marker_specs:
        spec = str(spec).strip().lower()
        if not spec:
            continue

        if "*" in spec:
            prefix = spec.split("*", 1)[0]
            if cl.startswith(f"{prefix}__"):
                return True
            if cl.startswith(f"rel_{prefix}"):
                return True
        else:
            if cl.startswith(f"{spec}__"):
                return True
            if cl.startswith(f"rel_{spec}_"):
                return True
            if cl.startswith(f"rel_{spec}"):
                return True

    return False


def _reorder_output_columns(df: pd.DataFrame, params: ChromarkParams) -> pd.DataFrame:
    cols = list(df.columns)
    if "label" not in cols:
        return df

    nmco_prefix = getattr(params, "nmco_prefix", "nmco__")

    label_cols = ["label"]

    nmco_cols = sorted([c for c in cols if c.startswith(nmco_prefix)])

    bool_cols = [c for c in cols if c.endswith("_positive")]

    epi_cols = [c for c in cols if any(m in c.lower() for m in _EPI_MARKERS)]

    surface_cols = [c for c in cols if _surface_col_matches(c, params.surface_markers)]

    used = set(label_cols + nmco_cols + surface_cols + epi_cols + bool_cols)
    nucleus3d_cols = [c for c in cols if c not in used]

    ordered = label_cols + nmco_cols + nucleus3d_cols + surface_cols + epi_cols + bool_cols
    ordered += [c for c in cols if c not in set(ordered)]

    return df[ordered]


def _natural_marker_key(s: str):
    m = re.match(r"([A-Za-z]+)(\d+)(.*)", str(s))
    if m:
        return (m.group(1).lower(), int(m.group(2)), m.group(3).lower())
    return (str(s).lower(), -1, "")


# =========================
# Public: folder runner
# =========================
def run_chromark_extraction(
    seg_dir: str,
    params: ChromarkParams = ChromarkParams(),
    drop_qc_failed: bool = True,
    nmco_features_path: Optional[str] = None,
    write_marker_labels: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Expects:
      seg_dir/cell_patches/masks/cell_{i}/*.tif
      seg_dir/cell_patches/raw_single_channel/cell_{i}/{i}_{channel}_{z}.tif

    QC optional:
      seg_dir/qc_results.csv OR seg_dir/cell_features.csv with ['label', 'qc_pass']

    Writes:
      seg_dir/nuclear_features.csv
      seg_dir/marker_labels.csv, optional
      seg_dir/marker_labels.meta.json, only if marker labels written

    Returns:
      nuclear_features_df, marker_labels_df
    """
    # NMCO is part of the requested feature panel, not an optional best-effort
    # add-on, whenever params.use_nmco=True.  Check once before entering the
    # per-cell loop; otherwise the loop's defensive exception handler can skip
    # every cell and still leave behind an apparently valid empty CSV.
    if params.use_nmco and (not _NMCO_AVAILABLE or run_nuclear_chromatin_feat_ext is None):
        detail = (
            f"{type(_NMCO_IMPORT_ERROR).__name__}: {_NMCO_IMPORT_ERROR}"
            if _NMCO_IMPORT_ERROR is not None
            else "unknown import error"
        )
        raise RuntimeError(
            "NMCO was requested (params.use_nmco=True), but it is not importable "
            f"in this Python environment. Original import error: {detail}"
        ) from _NMCO_IMPORT_ERROR

    masks_root = os.path.join(seg_dir, "cell_patches", "masks")
    raw_root = os.path.join(seg_dir, "cell_patches", "raw_single_channel")

    if not os.path.isdir(masks_root) or not os.path.isdir(raw_root):
        raise RuntimeError("Expected cell_patches/{masks,raw_single_channel} under seg_dir.")

    mask_cell_dirs = _collect_cell_dirs(masks_root)
    raw_cell_dirs = _collect_cell_dirs(raw_root)

    masks_by_id = {int(os.path.basename(d).split("_")[-1]): d for d in mask_cell_dirs}
    raw_by_id = {int(os.path.basename(d).split("_")[-1]): d for d in raw_cell_dirs}

    cell_ids = sorted(set(masks_by_id.keys()) & set(raw_by_id.keys()))

    rows: List[pd.Series] = []
    series_map: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}

    for lab in cell_ids:
        try:
            row, surface_series = extract_features_for_cell(
                cell_id=lab,
                masks_cell_dir=masks_by_id[lab],
                raw_cell_dir=raw_by_id[lab],
                params=params,
            )
            rows.append(row)
            series_map[lab] = surface_series
        except Exception as e:
            warnings.warn(f"Cell {lab}: feature extraction failed ({e}); skipping.")
            continue

    feats = pd.DataFrame(rows)

    nf_csv = os.path.join(seg_dir, "nuclear_features.csv")

    if feats.empty:
        pd.DataFrame(columns=["label"]).to_csv(nf_csv, index=False)
        return feats, pd.DataFrame(columns=["label"])

    qc_df = None
    for p in (os.path.join(seg_dir, "qc_results.csv"), os.path.join(seg_dir, "cell_features.csv")):
        if os.path.exists(p):
            tmp = pd.read_csv(p)
            if {"label", "qc_pass"}.issubset(tmp.columns):
                qc_df = tmp[["label", "qc_pass"]].copy()
                break

    if qc_df is not None:
        qc_df["label"] = qc_df["label"].apply(_to_label_int).astype("Int64")
        qc_df = qc_df.dropna(subset=["label"]).copy()
        qc_df["label"] = qc_df["label"].astype(int)

    feats["label"] = feats["label"].astype(int)

    if qc_df is not None:
        feats = feats.merge(qc_df, on="label", how="left")
        feats["qc_pass"] = feats["qc_pass"].fillna(False).astype(bool)

        if drop_qc_failed:
            feats = feats[feats["qc_pass"] == True].copy()
            passed_ids = feats["label"].astype(int).tolist()
            series_map = {
                int(k): v
                for k, v in series_map.items()
                if int(k) in passed_ids
            }

    if feats.empty:
        pd.DataFrame(columns=["label"]).to_csv(nf_csv, index=False)
        return feats, pd.DataFrame(columns=["label"])

    # Use markers actually discovered from the cell patch files.
    surface_markers_present = sorted(
        {
            sm
            for lab in feats["label"].astype(int).tolist()
            for sm in series_map.get(int(lab), {}).keys()
        },
        key=_natural_marker_key,
    )

    thr_meta: Dict[str, Dict[str, Any]] = {}
    marker_labels_df = pd.DataFrame({"label": feats["label"].astype(int)})

    for sm in surface_markers_present:
        vals = []

        for lab in feats["label"].astype(int).tolist():
            SS = series_map.get(int(lab), {}).get(sm, {})
            Ez = SS.get("E", np.array([]))
            Ez = Ez[np.isfinite(Ez)]

            if Ez.size == 0:
                vals.append(np.nan)
            else:
                k = int(min(params.topk_for_fit, Ez.size))
                vals.append(float(np.mean(np.sort(Ez)[-k:])))

        vec = np.array(vals, dtype=float)
        vec = vec[np.isfinite(vec)]

        thr, method = _gmm_threshold(
            vec,
            use_log1p=params.use_log1p,
            posterior_cut=params.posterior_cut,
            min_n=params.gmm_min_n,
            fallback_quantile=params.gmm_fallback_quantile,
        )

        thr_meta[sm] = {
            "method": method,
            "thr_on_E_topK": float(thr) if np.isfinite(thr) else None,
            "posterior_cut_used": float(params.posterior_cut),
            "z_min_run_len": int(params.z_min_run_len),
            "coverage_frac_min": float(params.coverage_frac_min),
            "ring_border_max_frac": float(params.ring_border_max_frac),

            "ring_px_2d": int(params.ring_px_2d),
            "inner_ring_px_2d": int(params.inner_ring_px_2d),
            "outer_ring_px_2d": int(params.outer_ring_px_2d),
            "ring_vox_3d": int(params.ring_vox_3d),

            "topk_for_fit": int(params.topk_for_fit),
            "use_log1p": bool(params.use_log1p),
            "median_smooth_z": int(params.median_smooth_z),

            "gmm_min_n": int(params.gmm_min_n),
            "gmm_fallback_quantile": float(params.gmm_fallback_quantile),

            "n_cells_for_fit": int(vec.size),
        }

        calls = []

        for lab in feats["label"].astype(int).tolist():
            SS = series_map.get(int(lab), {}).get(sm, None)

            if SS is None:
                calls.append(False)
                continue

            Ez, Cz, Bz = SS["E"], SS["cov"], SS["border"]

            calls.append(_apply_z_consistency(
                E_z=Ez,
                C_z=Cz,
                B_z=Bz,
                thr=float(thr),
                params=params,
            ))

        feats[f"{sm}_positive"] = np.array(calls, dtype=bool)
        marker_labels_df[f"{sm}_positive"] = feats[f"{sm}_positive"].astype(bool).values

    if "qc_pass" in feats.columns:
        feats = feats.drop(columns=["qc_pass"], errors="ignore")

    feats = _merge_nmco_csv_if_provided(feats, nmco_features_path)

    marker_labels_df["label"] = marker_labels_df["label"].astype(int)
    feats["label"] = feats["label"].astype(int)

    feats = feats.drop_duplicates(subset=["label"], keep="first").copy()

    marker_labels_df = marker_labels_df.merge(feats[["label"]], on="label", how="right")

    for c in marker_labels_df.columns:
        if c != "label":
            marker_labels_df[c] = marker_labels_df[c].fillna(False).astype(bool)

    feats = _reorder_output_columns(feats, params)

    feats.to_csv(nf_csv, index=False)

    if write_marker_labels:
        ml_csv = os.path.join(seg_dir, "marker_labels.csv")
        marker_labels_df.to_csv(ml_csv, index=False)

        with open(os.path.join(seg_dir, "marker_labels.meta.json"), "w") as f:
            json.dump(thr_meta, f, indent=2)

    return feats, marker_labels_df
