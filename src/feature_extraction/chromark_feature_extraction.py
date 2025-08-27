from __future__ import annotations
import os, re, math, json, warnings
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.interpolate import interp1d
from scipy.stats.mstats import kurtosis, skew
import tifffile as tiff

from skimage import morphology, measure
from skimage.measure import regionprops_table, regionprops, marching_cubes, mesh_surface_area


# =========================
# Parameters & small utils
# =========================
@dataclass
class ChromarkParams:
    # ---- surface marker logic (works for CD3/CD4/CD8/...) ----
    surface_markers: Tuple[str, ...] = ("CD3", "CD4", "CD8", "CD14", "CD25", "CD69", "CD19")
    ring_px_2d: int = 4                  # membrane ring width (pixels) per-slice
    ring_vox_3d: int = 1                 # 3D ring width (voxels) for summaries
    outer_ring_px_2d: int = 6            # background ring width outside membrane
    z_min_run_len: int = 4               # >= this many contiguous z above cut → positive
    posterior_cut: float = 0.95          # mixture posterior for "high" component
    use_log1p: bool = True               # transform for mixture fitting
    topk_for_fit: int = 3                # use mean of top-K E_z per cell for global cut
    median_smooth_z: int = 3             # median filter window for E_z smoothing
    coverage_frac_min: float = 0.30      # min fraction of ring pixels above bg on a slice
    enrichment_floor: float = 0.05       # minimum allowed global cut on E_z
    ring_border_max_frac: float = 0.20   # if too much ring touches crop border → don't call

    # segmentation sanity (we trust your masks; this is a light guard)
    min_size_vox: int = 200

    # quantification
    rdp_bins: int = 10                   # radial distribution bins
    voxel_size: Tuple[float,float,float] = (1,1,1)   # (Z,Y,X)

    # behavior for "rel_*" features for surface markers
    ring_for_rel: bool = True            # if True, rel_<marker>_* use ring ROI (recommended)


# ---- folder helpers ----
def _sorted_by_z(files: List[str]) -> List[str]:
    def znum(p):
        m = re.search(r'_(\d+)\.tif$', os.path.basename(p))
        return int(m.group(1)) if m else 0
    return sorted(files, key=znum)

def _read_stack(paths: List[str]) -> np.ndarray:
    return np.stack([tiff.imread(p) for p in _sorted_by_z(paths)], axis=0).astype(np.float32)

def _collect_cell_dirs(root: str) -> List[str]:
    root_dirs = []
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isdir(p) and d.startswith("cell_"):
            root_dirs.append(p)
    return sorted(root_dirs, key=lambda x: int(os.path.basename(x).split("_")[-1]))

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
    for i in range(pad, len(xp)-pad):
        out[i] = np.median(xp[i-pad:i+pad+1])
    return out[pad:-pad]


# ==============================
# Chromark-style core functions
# ==============================

def get_selem_z_xy_resolution(k: int = 5):
    selem = np.zeros([2*k+1, 2*k+1])
    selem[k, :] = 1
    selem[:, k] = 1
    selem_2 = np.zeros([2*k+1, 2*k+1])
    selem_2[k, k] = 1
    selem = np.stack([selem_2, selem, selem_2], axis=0)
    return selem

def describe_image_intensities(image: np.ndarray, description: str, mask: np.ndarray):
    masked = np.ma.array(image, mask=~mask.astype(bool))
    volume = int(np.sum(mask))
    volume = max(1, volume)
    features = {
        f"rel_{description}_int": float(masked.sum() / volume),
        f"min_{description}_int": float(np.min(masked)),
        f"max_{description}_int": float(np.max(masked)),
        f"mean_{description}_int": float(masked.mean()),
        f"std_{description}_int":  float(masked.std()),
        f"q25_{description}_int":  float(np.nanpercentile(masked.astype(float).filled(np.nan), 25)),
        f"q75_{description}_int":  float(np.nanpercentile(masked.astype(float).filled(np.nan), 75)),
        f"median_{description}_int": float(np.ma.median(masked)),
        f"kurtosis_{description}_int": float(kurtosis(masked.ravel())),
        f"skewness_{description}_int":  float(skew(masked.ravel())),
    }
    return features

def get_radial_profile_masks(mask, selem=None):
    masks = [mask]
    if selem is None:
        selem = get_selem_z_xy_resolution(k=5)
    for _ in range(len(mask)):
        masks.append(ndi.binary_erosion(masks[-1], selem))
    return masks

def get_radial_distribution(image, object_mask, bins=10, selem=None):
    rp = regionprops(np.uint8(object_mask), image)[0]
    sliced_mask = rp.image
    sliced_image = rp.intensity_image
    rp_masks = get_radial_profile_masks(sliced_mask, selem=selem)
    rdp = []
    for m in rp_masks:
        rdp.append(np.sum(sliced_image * np.uint8(m)))
    zpos = rdp.index(0) + 1 if 0 in rdp else len(rdp)
    rdp = np.array(rdp[:zpos])
    total = rdp[0] if len(rdp) else 1.0
    rdp = rdp / (total if total != 0 else 1.0)
    rdp = rdp[::-1]
    radii = np.linspace(0, bins, num=len(rdp))
    radii_new = np.linspace(0, bins, num=bins)
    spl = interp1d(radii, rdp, kind="linear", fill_value="extrapolate")
    return spl(radii_new)

def get_chromatin_features_3d(dapi_image: np.ndarray, nucleus_mask: np.ndarray,
                              k: float = 1.5, bins: int = 10, selem=None,
                              compute_rdp: bool = True):
    masked = np.ma.array(dapi_image, mask=~np.array(nucleus_mask, dtype=bool))
    hc_thr = masked.mean() + k * masked.std()
    hc_mask = masked > hc_thr
    ec_mask = masked <= hc_thr
    hc_vol = int(hc_mask.astype(np.int8).sum())
    ec_vol = int(ec_mask.sum())
    total = hc_vol + ec_vol if (hc_vol + ec_vol) > 0 else 1
    features = {
        "rel_hc_volume": hc_vol / total,
        "rel_ec_volume": ec_vol / total,
        "hc_ec_ratio_3d": (hc_vol / max(1, ec_vol)),
        "nuclear_mean_int": float(masked.mean()),
        "nuclear_std_int": float(masked.std()),
    }
    if compute_rdp:
        rdps = get_radial_distribution(dapi_image, nucleus_mask, bins=bins, selem=selem)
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
        "convex_image", "equivalent_diameter", "extent",
        "major_axis_length", "minor_axis_length", "solidity",
    ]
    morph = regionprops_table(
        np.uint8(nucleus_mask), dapi_image,
        properties=morph_props, separator="_"
    )
    morph = {k: v[0] for k, v in morph.items()}
    morph["nuclear_volume"] = int(np.sum(nucleus_mask))
    morph["convex_hull_vol"] = int(np.sum(morph["convex_image"]))
    morph["concavity_3d"] = (morph["convex_hull_vol"] - morph["nuclear_volume"]) / max(1, morph["convex_hull_vol"])
    del morph["convex_image"]
    try:
        verts, faces, _, _ = marching_cubes(nucleus_mask.astype(np.uint8), 0.0)
        morph["surface_area"] = float(mesh_surface_area(verts, faces))
    except Exception:
        morph["surface_area"] = np.nan
    chrom = get_chromatin_features_3d(dapi_image, nucleus_mask, bins=bins, selem=selem, compute_rdp=compute_rdp)
    return dict(**morph, **chrom)


# ==========================
# Per-channel & ring helpers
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
    return np.logical_and(morphology.dilation(mask2d.astype(bool), selem2d), ~mask2d.astype(bool))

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
    border[0,:] = True; border[-1,:] = True; border[:,0] = True; border[:,-1] = True
    touches = np.logical_and(mask2d_ring, border).sum()
    return float(touches) / float(mask2d_ring.sum())


# =========================
# Robust thresholding (no sklearn)
# =========================

def _two_gaussian_em(X: np.ndarray, max_iter: int = 100) -> Tuple[float,float,float,float,float]:
    """
    Simple 2-Gaussian EM on 1D data X (already transformed if desired).
    Returns (mu1, s1, pi1, mu2, s2) with s* = std (not var).
    """
    X = X.ravel().astype(float)
    N = X.size
    if N < 5:
        m = float(np.mean(X)) if N else 0.0
        s = float(np.std(X)) if N else 1.0
        return (m, s, 0.5, m+1e-3, s)

    # init by quantiles
    q33, q66 = np.quantile(X, [0.33, 0.66])
    mu1, mu2 = float(min(q33, q66)), float(max(q33, q66))
    if abs(mu1 - mu2) < 1e-6:
        mu1, mu2 = float(np.min(X)), float(np.max(X))
    pi1 = 0.5
    s1 = s2 = float(np.std(X) + 1e-6)

    def _pdf(xv, m, s):
        s = max(s, 1e-6)
        return np.exp(-0.5*((xv-m)/s)**2) / (s*math.sqrt(2*math.pi))

    last_ll = -np.inf
    for _ in range(max_iter):
        p1 = pi1 * _pdf(X, mu1, s1)
        p2 = (1.0 - pi1) * _pdf(X, mu2, s2)
        denom = p1 + p2 + 1e-18
        r1 = p1 / denom
        r2 = 1.0 - r1

        N1 = np.sum(r1); N2 = N - N1
        if N1 < 1e-6 or N2 < 1e-6:
            break

        mu1 = float(np.sum(r1 * X) / (N1 + 1e-12))
        mu2 = float(np.sum(r2 * X) / (N2 + 1e-12))
        s1  = float(np.sqrt(np.sum(r1 * (X - mu1)**2) / (N1 + 1e-12)) + 1e-6)
        s2  = float(np.sqrt(np.sum(r2 * (X - mu2)**2) / (N2 + 1e-12)) + 1e-6)
        pi1 = float(N1 / (N + 1e-12))

        ll = float(np.sum(np.log(denom + 1e-18)))
        if abs(ll - last_ll) < 1e-6:
            break
        last_ll = ll

    return (mu1, s1, pi1, mu2, s2)

def _gmm_threshold(x: np.ndarray, posterior_cut=0.95, use_log1p=True,
                   floor: float = 0.03, cap: float = 0.18):
    """
    Global automatic cut on per-cell E_topK values.
    - Ignores near-zeros for fitting
    - Simple 2-Gaussian EM in 1D, honoring 'posterior_cut'
    - Also computes robust cut = median + 3*MAD (original scale)
    - Final cut = clip(min(EM_cut, robust_cut), floor, cap)
    """
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, "none"

    eps = 1e-6
    x_pos = x[x > eps]
    if x_pos.size < 5:
        thr = np.quantile(x[x >= 0], 0.90) if np.any(x >= 0) else floor
        return float(np.clip(thr, floor, cap)), "fallback"

    # robust (original scale)
    med = float(np.median(x_pos))
    mad = float(np.median(np.abs(x_pos - med))) + 1e-9
    thr_robust = med + 3.0 * mad

    # EM on transformed scale
    X = np.log1p(x_pos) if use_log1p else x_pos
    mu1, s1, pi1, mu2, s2 = _two_gaussian_em(X)

    # hi component
    hi_mu, hi_s, hi_pi = (mu1, s1, pi1) if mu1 >= mu2 else (mu2, s2, 1.0 - pi1)
    lo_mu, lo_s, lo_pi = (mu2, s2, 1.0 - pi1) if mu1 >= mu2 else (mu1, s1, pi1)

    grid = np.linspace(min(X), max(X), 512)
    def _n(m, s, x): s=max(s,1e-6); return np.exp(-0.5*((x-m)/s)**2)/(s*np.sqrt(2*np.pi))
    post_hi = (hi_pi*_n(hi_mu, hi_s, grid)) / (hi_pi*_n(hi_mu, hi_s, grid) + lo_pi*_n(lo_mu, lo_s, grid) + 1e-18)

    target = float(np.clip(posterior_cut, 0.50, 0.99))
    thr_X = float(grid[int(np.argmin(np.abs(post_hi - target)))])
    thr_em = float(np.expm1(thr_X)) if use_log1p else thr_X

    thr = min(thr_em, thr_robust)
    return float(np.clip(thr, floor, cap)), "gmm"




# =========================
# Surface marker enrichment per z
# =========================

def _surface_enrichment_series(marker_z: np.ndarray,
                               dapi_z: np.ndarray,
                               nuc_z: np.ndarray,
                               ring_px: int,
                               outer_px: int,
                               median_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      E_z: per-z enrichment = (mean(ring) - median(outer_ring)) / (median(nucleus) + eps)
      cov_z: per-z coverage = fraction of ring pixels above (outer_bg + 3*MAD)
      ring_border_frac_z: per-z fraction of ring pixels touching crop border
    """
    Z, H, W = marker_z.shape
    E = np.full(Z, np.nan, dtype=float)
    C = np.full(Z, np.nan, dtype=float)
    B = np.full(Z, np.nan, dtype=float)
    eps = 1e-9

    for z in range(Z):
        nuc = nuc_z[z] > 0
        if not np.any(nuc):
            continue
        ring = _ring_mask_2d(nuc, ring_px)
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
        B[z] = _ring_border_fraction(ring)

    # smooth enrichment
    E = _median_filter1d(E, median_k)
    return E, C, B


# =========================
# Main extraction functions
# =========================

def _assemble_label_stack_from_masks(masks_cell_dir: str) -> np.ndarray:
    files = [os.path.join(masks_cell_dir, f) for f in os.listdir(masks_cell_dir) if f.endswith(".tif")]
    if not files:
        raise RuntimeError(f"No mask TIFFs found in {masks_cell_dir}")
    return _read_stack(files) > 0  # (Z,Y,X) bool

# put near other small utils / loaders
CHAN_SYNONYMS = {
    "nuclear": ["nuclear", "dapi", "dna"],
}

def _load_channel_stack(raw_cell_dir: str, cell_id: int, name: str) -> Optional[np.ndarray]:
    """
    Load stack by channel name; case-insensitive; honors synonyms for 'nuclear'.
    Looks in raw_single_channel/<cell_X> and processed_single_channel/<cell_X> (if present).
    """
    parent = os.path.dirname(raw_cell_dir)
    proc_root = os.path.join(parent.replace("raw_single_channel", ""), "processed_single_channel")
    search_roots = [raw_cell_dir]
    if os.path.isdir(proc_root):
        search_roots.insert(0, os.path.join(proc_root, os.path.basename(raw_cell_dir)))

    candidates = [name]
    if name.lower() in CHAN_SYNONYMS:
        candidates = CHAN_SYNONYMS[name.lower()]

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        # collect any files matching {cellid}_{cand}_{z}.tif (case-insensitive)
        files = []
        flist = os.listdir(root)
        for cand in candidates:
            pat = re.compile(rf"^{cell_id}_{cand}_(\d+)\.tif$", flags=re.IGNORECASE)
            for fname in flist:
                if pat.match(fname):
                    files.append(os.path.join(root, fname))
        if files:
            return _read_stack(files)
    return None

def _load_first_available(raw_cell_dir: str, cell_id: int, names: List[str]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Try a list of channel names; return (stack, chosen_name) for the first found, else (None, None)."""
    for nm in names:
        stk = _load_channel_stack(raw_cell_dir, cell_id, nm)
        if stk is not None:
            return stk, nm
    return None, None


def extract_features_for_cell(cell_id: int,
                              masks_cell_dir: str,
                              raw_cell_dir: str,
                              params: ChromarkParams) -> Tuple[pd.Series, Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    """
    Returns:
      row: pd.Series of all features for this cell (index includes 'label')
      surface_series: dict per-surface-marker -> {'E': np.ndarray, 'cov': np.ndarray, 'border': np.ndarray}
      mid_rel: dict of middle-z DNA-normalized rel for convenience
    """
    mask_z = _assemble_label_stack_from_masks(masks_cell_dir)               # (Z,Y,X) bool
    Z = mask_z.shape[0]
    mid = _middle_z(Z)

    # --- DAPI / nuclear (robust to 'nuclear'/'DAPI'/'dna')
    dapi, _dapi_name = _load_first_available(raw_cell_dir, cell_id, ["nuclear", "DAPI", "dna"])
    if dapi is None:
        raise RuntimeError(f"Missing nuclear/DAPI stack for cell {cell_id}")

    # --- epigenetic marker: accept either H3K9me3 or H3K27Ac
    h3, epi_name = _load_first_available(raw_cell_dir, cell_id, ["H3K9me3", "H3K27Ac"])
    epi_tag = epi_name.lower() if epi_name is not None else None

    # sanitize nucleus mask
    mask_z = morphology.remove_small_objects(mask_z, min_size=params.min_size_vox)

    # --- 3D morphological + chromatin features
    m3d = compute_all_morphological_chromatin_features_3d(
        dapi_image=dapi, nucleus_mask=mask_z, bins=params.rdp_bins, selem=get_selem_z_xy_resolution()
    )

    # --- DAPI summaries (3D + 2D)
    f_dna_3d = describe_image_intensities(dapi, "dna_3d", mask_z)
    f_dna_2d = describe_image_intensities(dapi.max(axis=0), "dna_2d", mask_z.max(axis=0))
    dna2d = float(f_dna_2d.get("mean_dna_2d_int", np.nan))
    dna3d = float(f_dna_3d.get("mean_dna_3d_int", np.nan))

        # --- epigenetic (features only; no binarization)
    f_epi_3d, f_epi_2d = {}, {}
    if h3 is not None and epi_tag is not None:
        f_epi_3d = describe_image_intensities(h3, f"{epi_tag}_3d", mask_z)
        f_epi_2d = describe_image_intensities(h3.max(axis=0), f"{epi_tag}_2d", mask_z.max(axis=0))

    # --- Surface markers (generic) — case-insensitive discovery
    avail_markers = set()
    for f in os.listdir(raw_cell_dir):
        m = re.match(rf"^{cell_id}_(\w+)_\d+\.tif$", f, flags=re.IGNORECASE)
        if m:
            avail_markers.add(m.group(1).upper())

    surface_to_use = [sm for sm in params.surface_markers if sm.upper() in avail_markers]
    surface_series: Dict[str, Dict[str, np.ndarray]] = {}
    surface_mid_rel: Dict[str, float] = {}

    nuc_mid = mask_z[mid]
    ring_mid = _ring_mask_2d(nuc_mid, params.ring_px_2d)

    for sm in surface_to_use:
        stk = _load_channel_stack(raw_cell_dir, cell_id, sm)
        if stk is None:
            continue

        E, C, B = _surface_enrichment_series(
            marker_z=stk, dapi_z=dapi, nuc_z=mask_z,
            ring_px=params.ring_px_2d, outer_px=params.outer_ring_px_2d,
            median_k=params.median_smooth_z
        )
        surface_series[sm] = {"E": E, "cov": C, "border": B}

        ring3d = _ring_mask_3d(mask_z, params.ring_vox_3d)
        feats_3d_ring = describe_image_intensities(stk, f"{sm.lower()}_ring_3d", ring3d)
        feats_3d_in   = describe_image_intensities(stk, f"{sm.lower()}_3d", mask_z)
        feats_2d_ring = describe_image_intensities(stk.max(axis=0), f"{sm.lower()}_ring_2d", ring_mid)
        feats_2d_in   = describe_image_intensities(stk.max(axis=0), f"{sm.lower()}_2d", nuc_mid)

        row_rel_2d = feats_2d_ring.get(f"mean_{sm.lower()}_ring_2d_int", np.nan) if params.ring_for_rel else feats_2d_in.get(f"mean_{sm.lower()}_2d_int", np.nan)
        row_rel_3d = feats_3d_ring.get(f"mean_{sm.lower()}_ring_3d_int", np.nan) if params.ring_for_rel else feats_3d_in.get(f"mean_{sm.lower()}_3d_int", np.nan)

        surface_mid_rel[sm] = (float(row_rel_2d) / (dna2d + 1e-9)) if np.isfinite(row_rel_2d) and np.isfinite(dna2d) else np.nan

        feats_surface = {}
        feats_surface.update(feats_2d_in);   feats_surface.update(feats_2d_ring)
        feats_surface.update(feats_3d_in);   feats_surface.update(feats_3d_ring)

        feats_surface[f"rel_{sm.lower()}_2d_int"] = (float(row_rel_2d) / (dna2d + 1e-9)) if np.isfinite(row_rel_2d) and np.isfinite(dna2d) else np.nan
        feats_surface[f"rel_{sm.lower()}_3d_int"] = (float(row_rel_3d) / (dna3d + 1e-9)) if np.isfinite(row_rel_3d) and np.isfinite(dna3d) else np.nan

        # prefix non-canonical cols with marker name
        for k, v in list(feats_surface.items()):
            feats_surface[k] = float(v) if np.isfinite(v) else np.nan

        if 'surface_feats_all' not in locals():
            surface_feats_all = {}
        for k, v in feats_surface.items():
            if k.startswith("rel_"):
                surface_feats_all[k] = v
            else:
                surface_feats_all[f"{sm.lower()}__{k}"] = v

    # --- pack row
    row = {"label": int(cell_id)}
    row.update(m3d)
    row.update(f_dna_2d); row.update(f_dna_3d)
    row.update(f_epi_2d);  row.update(f_epi_3d)
    if 'surface_feats_all' in locals():
        row.update(surface_feats_all)

    return pd.Series(row), surface_series, surface_mid_rel


# =========================
# Labeling logic (global fit + z-rule)
# =========================

def _apply_z_consistency(E_z: np.ndarray, C_z: np.ndarray, B_z: np.ndarray,
                         thr: float, params: ChromarkParams) -> bool:
    ok = (E_z > thr) & (C_z >= params.coverage_frac_min) & np.isfinite(E_z) & np.isfinite(C_z)
    # border check at middle z (cheap & effective)
    # if too much ring is clipped at crop border, don't call positive
    mid = _middle_z(len(E_z))
    if np.isfinite(B_z[mid]) and B_z[mid] > params.ring_border_max_frac:
        return False
    return _longest_run(ok) >= params.z_min_run_len


# =========================
# Public: folder runner
# =========================

def run_chromark_extraction(seg_dir: str,
                            params: ChromarkParams = ChromarkParams(),
                            drop_qc_failed: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    seg_dir = .../segmentation
      expects:
        seg_dir/cell_patches/masks/cell_{i}/*.tif
        seg_dir/cell_patches/raw_single_channel/cell_{i}/{i}_{channel}_{z}.tif
      also reads QC from:
        seg_dir/qc_results.csv  OR  seg_dir/cell_features.csv with ['label','qc_pass']

    Writes:
      seg_dir/nuclear_features.csv
      seg_dir/marker_labels.csv

    Returns:
      (nuclear_features_df, marker_labels_df)
    """
    masks_root = os.path.join(seg_dir, "cell_patches", "masks")
    raw_root   = os.path.join(seg_dir, "cell_patches", "raw_single_channel")
    if not os.path.isdir(masks_root) or not os.path.isdir(raw_root):
        raise RuntimeError("Expected cell_patches/{masks,raw_single_channel} under seg_dir.")

    # Collect cells
    mask_cell_dirs = _collect_cell_dirs(masks_root)
    raw_cell_dirs  = _collect_cell_dirs(raw_root)
    masks_by_id = {int(os.path.basename(d).split("_")[-1]): d for d in mask_cell_dirs}
    raw_by_id   = {int(os.path.basename(d).split("_")[-1]): d for d in raw_cell_dirs}
    cell_ids = sorted(set(masks_by_id.keys()) & set(raw_by_id.keys()))

    rows = []
    series_map: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    topk_stat_per_marker: Dict[str, List[float]] = {}

    for lab in cell_ids:
        try:
            row, surface_series, surface_mid_rel = extract_features_for_cell(
                cell_id=lab,
                masks_cell_dir=masks_by_id[lab],
                raw_cell_dir=raw_by_id[lab],
                params=params
            )
            rows.append(row)
            series_map[lab] = surface_series

            # collect top-K per-marker stats for global cut
            for sm, SS in surface_series.items():
                Ez = SS["E"]; Ez = Ez[np.isfinite(Ez)]
                if Ez.size == 0:
                    val = np.nan
                else:
                    topk = int(min(params.topk_for_fit, Ez.size))
                    val = float(np.mean(np.sort(Ez)[-topk:]))
                topk_stat_per_marker.setdefault(sm, []).append(val)
        except Exception as e:
            warnings.warn(f"Cell {lab}: feature extraction failed ({e}); skipping.")
            continue

    feats = pd.DataFrame(rows)

    # (A) If no rows at all (e.g., no matching cell folders), write empty outputs and return
    if feats.empty:
        nf_csv = os.path.join(seg_dir, "nuclear_features.csv")
        ml_csv = os.path.join(seg_dir, "marker_labels.csv")
        pd.DataFrame(columns=["label"]).to_csv(nf_csv, index=False)
        pd.DataFrame(columns=["label"]).to_csv(ml_csv, index=False)
        # also write an empty meta to be explicit
        with open(os.path.join(seg_dir, "marker_labels.meta.json"), "w") as f:
            json.dump({}, f)
        warnings.warn("No features extracted (no cells). Wrote empty CSVs.")
        return feats, pd.DataFrame(columns=["label"])

        # QC
    qc_path_a = os.path.join(seg_dir, "qc_results.csv")
    qc_path_b = os.path.join(seg_dir, "cell_features.csv")
    qc_df = None
    for p in (qc_path_a, qc_path_b):
        if os.path.exists(p):
            tmp = pd.read_csv(p)
            if {'label','qc_pass'}.issubset(tmp.columns):
                qc_df = tmp[['label','qc_pass']].copy()
                break

    if qc_df is not None and drop_qc_failed:
        qc_df['label'] = qc_df['label'].astype(int)
        feats = feats.merge(qc_df, on='label', how='left')
        feats = feats[feats['qc_pass'] == True].copy()
        # keep only series for passed labels
        passed_ids = feats['label'].astype(int).tolist()
        series_map = {int(k): v for k, v in series_map.items() if int(k) in passed_ids}
    else:
        feats['qc_pass'] = True

    # (B) If QC dropped all rows, write empty outputs and return cleanly
    if feats.empty:
        nf_csv = os.path.join(seg_dir, "nuclear_features.csv")
        ml_csv = os.path.join(seg_dir, "marker_labels.csv")
        pd.DataFrame(columns=["label"]).to_csv(nf_csv, index=False)
        pd.DataFrame(columns=["label"]).to_csv(ml_csv, index=False)
        with open(os.path.join(seg_dir, "marker_labels.meta.json"), "w") as f:
            json.dump({}, f)
        print("[INFO] QC removed all cells → wrote empty CSVs and skipped thresholding.")
        return feats, pd.DataFrame(columns=["label"])

    # === Rebuild top-K stats *after* QC so thresholds use only passed cells ===
    topk_stat_per_marker = {}
    surface_markers_present = sorted({sm for d in series_map.values() for sm in d.keys()})
    for sm in surface_markers_present:
        vals = []
        for lab in feats['label'].astype(int).tolist():
            SS = series_map.get(int(lab), {}).get(sm, {})
            Ez = SS.get("E", np.array([]))
            Ez = Ez[np.isfinite(Ez)]
            if Ez.size == 0:
                vals.append(np.nan)
            else:
                k = int(min(params.topk_for_fit, Ez.size))
                vals.append(float(np.mean(np.sort(Ez)[-k:])))
        topk_stat_per_marker[sm] = vals
    

    # Global thresholds per surface marker
    thr_meta: Dict[str, Dict[str, float]] = {}
    calls_dict: Dict[str, List[bool]] = {}

    surface_markers_present = set()
    for v in series_map.values():
        surface_markers_present.update(v.keys())
    surface_markers_present = sorted(surface_markers_present)

    for sm in surface_markers_present:
        vec = np.array(topk_stat_per_marker.get(sm, []), dtype=float)
        vec = vec[np.isfinite(vec)]
        thr, method = _gmm_threshold(vec, posterior_cut=params.posterior_cut, use_log1p=params.use_log1p, floor=params.enrichment_floor)
        thr_meta[sm] = {
            "method": method,
            "thr_on_E_topK": float(thr),
            "z_min_run_len": params.z_min_run_len,
            "coverage_frac_min": params.coverage_frac_min,
            "enrichment_floor": params.enrichment_floor,
        }

        # per-cell z-rule using E_z & coverage and border guard
        calls = []
        lab_ids = feats['label'].astype(int).tolist()
        for lab in lab_ids:
            SS = series_map.get(int(lab), {}).get(sm, None)
            if SS is None:
                calls.append(False); continue
            Ez, Cz, Bz = SS["E"], SS["cov"], SS["border"]
            calls.append(_apply_z_consistency(Ez, Cz, Bz, thr, params))
        calls_dict[sm] = calls
        feats[f"{sm}_positive"] = np.array(calls, dtype=bool)

    # Save
    nf_csv = os.path.join(seg_dir, "nuclear_features.csv")
    feats.to_csv(nf_csv, index=False)

    # marker_labels: only surface marker booleans
    if surface_markers_present:
        md = pd.DataFrame({"label": feats["label"].astype(int)})
        for sm in surface_markers_present:
            md[f"{sm}_positive"] = feats[f"{sm}_positive"].astype(bool).values
    else:
        md = pd.DataFrame({"label": feats["label"].astype(int)})

    ml_csv = os.path.join(seg_dir, "marker_labels.csv")
    md.to_csv(ml_csv, index=False)
    with open(os.path.join(seg_dir, "marker_labels.meta.json"), "w") as f:
        json.dump(thr_meta, f, indent=2)

    return feats, md


# ==============
# Simple CLI
# ==============

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser("Chromark-style 3D feature extraction + robust surface marker labeling")
    p.add_argument("--seg_dir", required=True, help="Path to .../segmentation folder")
    p.add_argument("--surface_markers", type=str, default="CD3,CD4,CD8", help="Comma-separated list of surface marker channel names")
    p.add_argument("--ring_px_2d", type=int, default=4)
    p.add_argument("--outer_ring_px_2d", type=int, default=6)
    p.add_argument("--ring_vox_3d", type=int, default=1)
    p.add_argument("--z_min_run_len", type=int, default=4)
    p.add_argument("--posterior_cut", type=float, default=0.95)
    p.add_argument("--enrichment_floor", type=float, default=0.05)
    p.add_argument("--coverage_frac_min", type=float, default=0.30)
    p.add_argument("--topk_for_fit", type=int, default=3)
    p.add_argument("--median_smooth_z", type=int, default=3)
    p.add_argument("--voxel_size", type=str, default="[1,1,1]")
    p.add_argument("--ring_for_rel", action="store_true", default=True)
    args = p.parse_args()

    params = ChromarkParams(
        surface_markers=tuple([s.strip() for s in args.surface_markers.split(",") if s.strip()]),
        ring_px_2d=args.ring_px_2d,
        outer_ring_px_2d=args.outer_ring_px_2d,
        ring_vox_3d=args.ring_vox_3d,
        z_min_run_len=args.z_min_run_len,
        posterior_cut=args.posterior_cut,
        enrichment_floor=args.enrichment_floor,
        coverage_frac_min=args.coverage_frac_min,
        topk_for_fit=args.topk_for_fit,
        median_smooth_z=args.median_smooth_z,
        voxel_size=tuple(json.loads(args.voxel_size)),
        ring_for_rel=args.ring_for_rel,
    )

    feats, labels = run_chromark_extraction(args.seg_dir, params=params, drop_qc_failed=True)
    print(f"[OK] Saved nuclear_features.csv with {len(feats)} rows")
    print(f"[OK] Saved marker_labels.csv with {len(labels)} rows")
