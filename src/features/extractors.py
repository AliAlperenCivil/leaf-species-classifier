"""Mask-constrained classical leaf feature extraction (ADR-03 & ADR-06).

Extracts 112 deterministic, scale- and rotation-invariant float64 features
strictly from inside the OpenCV leaf masks produced by ``src/features/segmentation.py``:
  - ``shape``   (26): compoundness, petiole ratio, dimensionless region geometry,
                      log Hu moments, PCA width profile & bilateral asymmetry.
  - ``margin``  (44): Kumar et al. (ECCV 2012) multiscale integral disk curvature (HoCS),
                      Elliptic Fourier harmonic power (EFD), radial FFT & convexity defects.
  - ``texture`` (26): intra-leaf z-normalized uniform LBP, sentinel-isolated 32-level GLCM,
                      multiscale venation ridge energy, structure-tensor coherence & entropy.
  - ``color``   (16): strictly intra-mask L1 RGB chromaticity, ExG/GRVI, relative CIE Lab
                      chroma/hue & core-to-margin spatial differential.

Zero external background pixels are read by any descriptor (``max_abs_diff == 0.0``).
Shared identically across training cache generation, CLI prediction, and Streamlit demo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.features.segmentation import SegmentationConfig, SegmentationResult, segment_leaf

EXTRACTOR_VERSION: str = "1.0.0"
MAX_IMAGE_BYTES: int = 32 * 1024 * 1024  # 32 MB upload safety cap
MAX_IMAGE_PIXELS: int = 25_000_000  # 25 MP decompression-bomb cap

_HOCS_RADII: tuple[int, ...] = (3, 7, 13, 23)
_HOCS_BIN_EDGES: np.ndarray = np.array([0.0, 0.30, 0.45, 0.55, 0.70, 1.0001], dtype=np.float64)
_GLCM_DISTANCES: tuple[int, ...] = (1, 3)
_GLCM_ANGLES: tuple[float, ...] = (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)
_GLCM_PROPS: tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)


def _build_disk_kernels() -> dict[int, np.ndarray]:
    """Precompute exact 90-degree-symmetric Euclidean disk kernels for HoCS."""
    kernels: dict[int, np.ndarray] = {}
    for r in _HOCS_RADII:
        grid = np.arange(-r, r + 1, dtype=np.int32)
        yy, xx = np.meshgrid(grid, grid, indexing="ij")
        disk = ((yy * yy + xx * xx) <= r * r).astype(np.float64)
        disk /= float(disk.sum())
        kernels[r] = disk
    return kernels


def _symmetric_disk_u8(radius: int) -> np.ndarray:
    """Build an exact 90-degree-symmetric uint8 Euclidean disk kernel."""
    grid = np.arange(-radius, radius + 1, dtype=np.int32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    return ((yy * yy + xx * xx) <= radius * radius).astype(np.uint8)


_HOCS_KERNELS: dict[int, np.ndarray] = _build_disk_kernels()
_DISK_R1_U8: np.ndarray = _symmetric_disk_u8(1)
_DISK_R2_U8: np.ndarray = _symmetric_disk_u8(2)
_DISK_R5_U8: np.ndarray = _symmetric_disk_u8(5)

SHAPE_FEATURE_NAMES: tuple[str, ...] = (
    "shape_n_blade_components",
    "shape_largest_leaflet_area_share",
    "shape_leaflet_area_cv",
    "shape_petiole_to_blade_area_ratio",
    "shape_circularity",
    "shape_solidity",
    "shape_convexity",
    "shape_eccentricity",
    "shape_log_inertia_aspect",
    "shape_rot_rect_extent",
    "shape_rot_rect_aspect",
    "shape_equiv_radius_to_max_dist",
    "shape_hu_1",
    "shape_hu_2",
    "shape_hu_3",
    "shape_hu_4",
    "shape_hu_5",
    "shape_hu_6",
    "shape_hu_7_abs",
    "shape_width_end_min",
    "shape_width_end_max",
    "shape_width_quarter_min",
    "shape_width_quarter_max",
    "shape_width_mid",
    "shape_taper_asymmetry",
    "shape_bilateral_asymmetry",
)

MARGIN_FEATURE_NAMES: tuple[str, ...] = tuple(
    [
        f"margin_hocs_r{r}_{stat}"
        for r in _HOCS_RADII
        for stat in ("b0", "b1", "b2", "b3", "b4", "mean", "std")
    ]
    + [f"margin_efd_k{k}" for k in range(2, 12)]
    + [
        "margin_radial_std",
        "margin_radial_max_min_ratio",
        "margin_radial_hf_lf_ratio",
        "margin_defect_max_depth",
        "margin_defect_top3_mean_depth",
        "margin_defect_deep_count",
    ]
)

TEXTURE_FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"texture_lbp_u{i}" for i in range(10)]
    + [f"texture_glcm_d{d}_{prop}" for d in _GLCM_DISTANCES for prop in _GLCM_PROPS]
    + [
        "texture_venation_fine_mean",
        "texture_venation_coarse_mean",
        "texture_venation_p90_ratio",
        "texture_grad_mag_mean",
        "texture_grad_anisotropy",
        "texture_interior_entropy",
    ]
)

COLOR_FEATURE_NAMES: tuple[str, ...] = (
    "color_norm_r_mean",
    "color_norm_g_mean",
    "color_norm_b_mean",
    "color_norm_g_std",
    "color_exg_mean",
    "color_exg_iqr",
    "color_grvi_mean",
    "color_grvi_iqr",
    "color_lab_chroma_over_l_mean",
    "color_lab_chroma_over_l_iqr",
    "color_lab_hue_cos",
    "color_lab_hue_sin",
    "color_l_rel_iqr",
    "color_core_margin_norm_g_diff",
    "color_core_margin_grvi_diff",
    "color_core_margin_rel_l_diff",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "shape": SHAPE_FEATURE_NAMES,
    "margin": MARGIN_FEATURE_NAMES,
    "texture": TEXTURE_FEATURE_NAMES,
    "color": COLOR_FEATURE_NAMES,
}

FEATURE_NAMES: tuple[str, ...] = (
    SHAPE_FEATURE_NAMES
    + MARGIN_FEATURE_NAMES
    + TEXTURE_FEATURE_NAMES
    + COLOR_FEATURE_NAMES
)
N_FEATURES: int = len(FEATURE_NAMES)

ABLATION_PRESETS: dict[str, tuple[str, ...]] = {
    "shape_only": ("shape",),
    "shape_margin": ("shape", "margin"),
    "shape_margin_texture": ("shape", "margin", "texture"),
    "color_only": ("color",),
    "all_features": ("shape", "margin", "texture", "color"),
}


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for canonical area normalization and contour resampling."""

    canonical_blade_area: float = 16384.0  # sqrt(A) = 128 px
    contour_resample_points: int = 256
    glcm_levels: int = 32


def select_feature_indices(
    preset_or_groups: str | Iterable[str],
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> np.ndarray:
    """Return sorted integer column indices matching an ablation preset or group list."""
    if isinstance(preset_or_groups, str):
        if preset_or_groups in ABLATION_PRESETS:
            groups = ABLATION_PRESETS[preset_or_groups]
        elif preset_or_groups in FEATURE_GROUPS:
            groups = (preset_or_groups,)
        else:
            raise ValueError(
                f"Unknown feature preset or group: {preset_or_groups!r}. "
                f"Expected one of {sorted(ABLATION_PRESETS)} or {sorted(FEATURE_GROUPS)}."
            )
    else:
        groups = tuple(preset_or_groups)
        invalid = [g for g in groups if g not in FEATURE_GROUPS]
        if invalid:
            raise ValueError(f"Unknown feature group(s): {invalid}")

    allowed: set[str] = set()
    for g in groups:
        allowed.update(FEATURE_GROUPS[g])

    indices = [idx for idx, name in enumerate(feature_names) if name in allowed]
    return np.asarray(indices, dtype=np.int64)


def decode_bgr_image(source: Path | str | bytes | bytearray | np.ndarray) -> np.ndarray:
    """Decode a file path, raw bytes (Streamlit upload), or BGR array identically.

    Uses ``Path.read_bytes()`` + ``cv2.imdecode`` for paths so CLI path loading
    and Streamlit uploaded bytes produce bit-for-bit identical uint8 BGR arrays.
    Enforces byte-size and pixel-count caps against malformed inputs.
    """
    if isinstance(source, np.ndarray):
        bgr = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        file_size = path.stat().st_size
        if file_size > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image file exceeds {MAX_IMAGE_BYTES} byte safety limit: {file_size}"
            )
        raw = path.read_bytes()
        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV failed to decode image file: {path}")
    elif isinstance(source, (bytes, bytearray, memoryview)):
        if len(source) == 0:
            raise ValueError("Empty image byte buffer.")
        if len(source) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image buffer exceeds {MAX_IMAGE_BYTES} byte safety limit: {len(source)}"
            )
        buf = np.frombuffer(source, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("OpenCV failed to decode image bytes.")
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) BGR image, got {bgr.shape} {bgr.dtype}")
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h < 16 or w < 16:
        raise ValueError(f"Image too small: {(h, w)}")
    if h * w > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image resolution {w}x{h} exceeds {MAX_IMAGE_PIXELS} pixel safety limit."
        )
    return bgr


def _resample_contour_arclength(contour_xy: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed 2D contour (M, 2) uniformly by arc-length to (n_points, 2)."""
    pts = contour_xy.astype(np.float64)
    if len(pts) < 3:
        return np.zeros((n_points, 2), dtype=np.float64)

    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len <= 1e-9:
        return np.repeat(pts[0:1], n_points, axis=0)

    sample_s = np.linspace(0.0, total_len, n_points, endpoint=False)
    rx = np.interp(sample_s, cum_len, closed[:, 0])
    ry = np.interp(sample_s, cum_len, closed[:, 1])
    return np.column_stack([rx, ry])


def _extract_shape_features(
    full_mask: np.ndarray,
    blade_mask: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None, float]:
    """Extract 26 scale- and rotation-invariant macro-shape & asymmetry features."""
    blade_u8 = ((blade_mask > 0).astype(np.uint8)) * 255
    full_u8 = ((full_mask > 0).astype(np.uint8)) * 255
    blade_fg = blade_u8 > 0
    blade_area = float(blade_fg.sum())
    if blade_area < 4.0:
        return np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float64), [], None, 0.0

    # 1. Compoundness & petiole topology (4).
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(blade_u8, connectivity=8)
    comp_areas = [float(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc)]
    n_components = float(len(comp_areas))
    largest_share = max(comp_areas) / blade_area if comp_areas else 0.0
    if len(comp_areas) >= 2:
        ca = np.asarray(comp_areas, dtype=np.float64)
        leaflet_cv = float(ca.std() / max(1e-9, ca.mean()))
    else:
        leaflet_cv = 0.0
    petiole_px = float(np.logical_and(full_u8 > 0, ~blade_fg).sum())
    petiole_ratio = min(1.0, petiole_px / blade_area)

    # 2. Dimensionless region geometry (8).
    contours, _ = cv2.findContours(blade_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float64), [], None, blade_area
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
    main_contour = contours_sorted[0]
    all_pts = np.vstack(contours_sorted)

    total_perimeter = float(sum(cv2.arcLength(c, True) for c in contours_sorted))
    circularity = float((4.0 * math.pi * blade_area) / max(1e-9, total_perimeter * total_perimeter))

    hull = cv2.convexHull(all_pts)
    hull_area = float(cv2.contourArea(hull))
    hull_perimeter = float(cv2.arcLength(hull, True))
    solidity = float(min(1.0, blade_area / max(1.0, hull_area)))
    convexity = float(min(1.5, hull_perimeter / max(1e-9, total_perimeter)))

    moments = cv2.moments(blade_u8, binaryImage=True)
    mu20 = float(moments["mu20"])
    mu02 = float(moments["mu02"])
    mu11 = float(moments["mu11"])
    common = math.hypot(mu20 - mu02, 2.0 * mu11)
    lam1 = max(1e-12, 0.5 * (mu20 + mu02 + common))
    lam2 = max(0.0, 0.5 * (mu20 + mu02 - common))
    eccentricity = math.sqrt(max(0.0, 1.0 - (lam2 / lam1)))
    log_inertia_aspect = math.log1p(math.sqrt(lam1 / max(1e-12, lam2)))

    (_, _), (rw, rh), _ = cv2.minAreaRect(all_pts)
    rect_area = max(1.0, float(rw) * float(rh))
    rot_rect_extent = float(min(1.0, blade_area / rect_area))
    rot_rect_aspect = float(min(20.0, max(rw, rh) / max(1.0, min(rw, rh))))

    dist_map = cv2.distanceTransform(blade_u8, cv2.DIST_L2, 5)
    max_dist = max(1e-6, float(dist_map.max()))
    equiv_radius_to_max_dist = float(math.sqrt(blade_area / math.pi) / max_dist)

    # 3. Log-transformed Hu invariant moments (7).
    hu_raw = cv2.HuMoments(moments).ravel().astype(np.float64)
    hu_feats = []
    for k in range(6):
        val = float(hu_raw[k])
        sign = 1.0 if val >= 0.0 else -1.0
        hu_feats.append(-sign * math.log10(abs(val) + 1e-15))
    hu_feats.append(-math.log10(abs(float(hu_raw[6])) + 1e-15))

    # 4. PCA canonical width profile & bilateral asymmetry (7) — strictly flip-invariant.
    ys, xs = np.where(blade_fg)
    coords = np.column_stack([ys.astype(np.float64), xs.astype(np.float64)])
    centered = coords - coords.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1.0, float(len(coords)))
    _, eigvecs = np.linalg.eigh(cov)
    u_minor = eigvecs[:, 0]
    u_major = eigvecs[:, 1]

    proj_maj = centered @ u_major
    proj_min = centered @ u_minor
    p_lo = float(proj_maj.min())
    p_hi = float(proj_maj.max())
    maj_len = max(1e-6, p_hi - p_lo)
    t = (proj_maj - p_lo) / maj_len

    def _slice_width(pos: float, half_band: float = 0.04) -> float:
        sel = np.abs(t - pos) <= half_band
        if not np.any(sel):
            return 0.0
        vals = proj_min[sel]
        return float((vals.max() - vals.min()) / maj_len)

    w15 = _slice_width(0.15)
    w30 = _slice_width(0.30)
    w50 = _slice_width(0.50)
    w70 = _slice_width(0.70)
    w85 = _slice_width(0.85)

    width_end_min = min(w15, w85)
    width_end_max = max(w15, w85)
    width_q_min = min(w30, w70)
    width_q_max = max(w30, w70)
    taper_asym = abs(w15 - w85) / (w50 + 1e-6)

    # Bilateral reflection asymmetry across major axis averaged over 9 longitudinal bands.
    asym_vals: list[float] = []
    edges = np.linspace(0.0, 1.0, 10)
    for b in range(9):
        in_bin = (t >= edges[b]) & (t <= edges[b + 1] if b == 8 else t < edges[b + 1])
        if not np.any(in_bin):
            continue
        p_b = proj_min[in_bin]
        w_pos = max(0.0, float(p_b.max()))
        w_neg = max(0.0, float(-p_b.min()))
        denom = w_pos + w_neg
        if denom > 1e-6:
            asym_vals.append(abs(w_pos - w_neg) / denom)
    bilateral_asym = float(np.mean(asym_vals)) if asym_vals else 0.0

    feats = np.asarray(
        [
            n_components,
            largest_share,
            leaflet_cv,
            petiole_ratio,
            circularity,
            solidity,
            convexity,
            eccentricity,
            log_inertia_aspect,
            rot_rect_extent,
            rot_rect_aspect,
            equiv_radius_to_max_dist,
            *hu_feats,
            width_end_min,
            width_end_max,
            width_q_min,
            width_q_max,
            w50,
            taper_asym,
            bilateral_asym,
        ],
        dtype=np.float64,
    )
    return feats, contours_sorted, main_contour, blade_area


def _extract_margin_features(
    blade_mask: np.ndarray,
    main_contour: np.ndarray | None,
    blade_area: float,
    cfg: FeatureConfig,
) -> np.ndarray:
    """Extract 44 multiscale HoCS curvature, EFD harmonic, radial, and sinus features."""
    if main_contour is None or blade_area < 4.0:
        return np.zeros(len(MARGIN_FEATURE_NAMES), dtype=np.float64)

    blade_fg = blade_mask > 0
    ys, xs = np.where(blade_fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_u8 = ((blade_fg[y0:y1, x0:x1]).astype(np.uint8)) * 255

    # 1. Multiscale integral disk curvature (HoCS, Kumar et al. ECCV 2012) on canonical area (28).
    scale = math.sqrt(cfg.canonical_blade_area / blade_area)
    can_h = max(8, int(round(crop_u8.shape[0] * scale)))
    can_w = max(8, int(round(crop_u8.shape[1] * scale)))
    can_bin = (cv2.resize(crop_u8, (can_w, can_h), interpolation=cv2.INTER_NEAREST) > 0).astype(
        np.float64
    )
    pad = max(_HOCS_RADII) + 3
    can_pad = cv2.copyMakeBorder(
        can_bin, pad, pad, pad, pad, borderType=cv2.BORDER_CONSTANT, value=0.0
    )
    can_contours, _ = cv2.findContours(
        (can_pad > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    hocs_feats: list[float] = []
    if can_contours:
        b_pts = np.vstack(can_contours)[:, 0, :]  # (M, 2) -> (x, y)
        for r in _HOCS_RADII:
            resp = cv2.filter2D(
                can_pad,
                cv2.CV_64F,
                _HOCS_KERNELS[r],
                borderType=cv2.BORDER_CONSTANT,
            )
            vals = np.clip(resp[b_pts[:, 1], b_pts[:, 0]], 0.0, 1.0)
            hist, _ = np.histogram(vals, bins=_HOCS_BIN_EDGES)
            hist_norm = hist.astype(np.float64) / max(1.0, float(vals.size))
            hocs_feats.extend(hist_norm.tolist())
            hocs_feats.append(float(vals.mean()))
            hocs_feats.append(float(vals.std()))
    else:
        hocs_feats.extend([0.0] * (len(_HOCS_RADII) * 7))

    # 2. Rotation/start-point/reflection/scale-invariant Elliptic Fourier harmonic power (10).
    contour_xy = main_contour[:, 0, :].astype(np.float64)
    pts_n = _resample_contour_arclength(contour_xy, cfg.contour_resample_points)
    cx = float(pts_n[:, 0].mean())
    cy = float(pts_n[:, 1].mean())
    z = (pts_n[:, 0] - cx) + 1j * (pts_n[:, 1] - cy)
    Z = np.fft.fft(z) / float(cfg.contour_resample_points)
    p1 = math.hypot(abs(Z[1]), abs(Z[-1]))
    p1_safe = max(1e-12, p1)
    efd_feats = [math.hypot(abs(Z[k]), abs(Z[-k])) / p1_safe for k in range(2, 12)]

    # 3. Radial signature & convexity-defect sinus depths (6).
    radii = np.hypot(pts_n[:, 0] - cx, pts_n[:, 1] - cy)
    r_mean = max(1e-9, float(radii.mean()))
    r_norm = radii / r_mean
    radial_std = float(r_norm.std())
    radial_max_min = float(min(25.0, r_norm.max() / max(1e-6, float(r_norm.min()))))

    r_fft = np.abs(np.fft.rfft(r_norm - 1.0)) ** 2
    lf_energy = float(r_fft[2:8].sum())
    hf_energy = float(r_fft[12:64].sum())
    radial_hf_lf_ratio = float(hf_energy / max(1e-12, lf_energy + hf_energy))

    norm_depths: list[float] = []
    sqrt_area = math.sqrt(blade_area)
    try:
        peri = cv2.arcLength(main_contour, True)
        poly = cv2.approxPolyDP(main_contour, max(0.5, 0.001 * peri), True)
        if len(poly) >= 4:
            hull_idx = cv2.convexHull(poly, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(poly, hull_idx)
                if defects is not None:
                    for row in defects.reshape(-1, 4):
                        depth_px = float(row[3]) / 256.0
                        norm_depths.append(depth_px / sqrt_area)
    except cv2.error:
        norm_depths = []

    if norm_depths:
        norm_depths.sort(reverse=True)
        defect_max = float(norm_depths[0])
        top3 = norm_depths[:3] + [0.0] * max(0, 3 - len(norm_depths))
        defect_top3_mean = float(np.mean(top3))
        defect_deep_count = float(sum(1 for d in norm_depths if d > 0.08))
    else:
        defect_max = 0.0
        defect_top3_mean = 0.0
        defect_deep_count = 0.0

    return np.asarray(
        [
            *hocs_feats,
            *efd_feats,
            radial_std,
            radial_max_min,
            radial_hf_lf_ratio,
            defect_max,
            defect_top3_mean,
            defect_deep_count,
        ],
        dtype=np.float64,
    )


def _prepare_interior_crop(
    image_bgr: np.ndarray,
    blade_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return zero-background-isolated (masked_bgr, blade_crop_u8, eroded_interior_bool)."""
    blade_fg = blade_mask > 0
    if int(blade_fg.sum()) < 16:
        return None

    h, w = blade_fg.shape[:2]
    ys, xs = np.where(blade_fg)
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(h, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(w, int(xs.max()) + 3)

    blade_crop_bool = blade_fg[y0:y1, x0:x1]
    blade_crop_u8 = (blade_crop_bool.astype(np.uint8)) * 255

    # Hard mask isolation: overwrite every external pixel before ANY spatial operation.
    masked_bgr = image_bgr[y0:y1, x0:x1].copy()
    masked_bgr[~blade_crop_bool] = 0

    eroded = cv2.erode(blade_crop_u8, _DISK_R2_U8) > 0
    if int(eroded.sum()) < 64:
        eroded = cv2.erode(blade_crop_u8, _DISK_R1_U8) > 0
    if int(eroded.sum()) < 16:
        eroded = blade_crop_bool

    return masked_bgr, blade_crop_u8, eroded


def _extract_texture_features(
    masked_bgr: np.ndarray,
    blade_crop_u8: np.ndarray,
    eroded_bool: np.ndarray,
    cfg: FeatureConfig,
) -> np.ndarray:
    """Extract 26 strictly interior z-normalized LBP, sentinel-GLCM & venation features."""
    gray_raw = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    blade_bool = blade_crop_u8 > 0

    # Intra-leaf z-normalization removes uniform frontlit/backlit exposure gain & offset.
    leaf_vals = gray_raw[blade_bool]
    mu = float(leaf_vals.mean())
    sigma = float(leaf_vals.std())

    z_img = np.full(gray_raw.shape, 128.0, dtype=np.float64)
    if sigma > 1e-6:
        z_leaf = np.clip((leaf_vals - mu) / sigma, -3.0, 3.0)
        z_img[blade_bool] = (z_leaf + 3.0) * (255.0 / 6.0)
    z_u8 = np.clip(np.rint(z_img), 0.0, 255.0).astype(np.uint8)

    # 1. Rotation-invariant uniform LBP (P=8, R=1 -> 10 bins) strictly on eroded interior (10).
    lbp = local_binary_pattern(z_u8, P=8, R=1, method="uniform")
    lbp_vals = lbp[eroded_bool]
    lbp_hist, _ = np.histogram(lbp_vals, bins=np.arange(11, dtype=np.float64))
    lbp_norm = lbp_hist.astype(np.float64) / max(1.0, float(lbp_vals.size))

    # 2. Sentinel-isolated 32-level GLCM (0=outside, 1..32=interior) across 2 distances (10).
    q_levels = cfg.glcm_levels
    q_img = np.zeros(z_u8.shape, dtype=np.uint8)
    q_vals = np.floor(z_u8[eroded_bool].astype(np.float64) * (q_levels / 256.0)).astype(np.uint8)
    q_vals = np.clip(q_vals, 0, q_levels - 1) + 1
    q_img[eroded_bool] = q_vals

    glcm_full = graycomatrix(
        q_img,
        distances=list(_GLCM_DISTANCES),
        angles=list(_GLCM_ANGLES),
        levels=q_levels + 1,
        symmetric=True,
        normed=False,
    )
    # Discard row 0 and col 0 to eliminate 100% of background & boundary pairs.
    glcm_in = glcm_full[1:, 1:, :, :].astype(np.float64)
    sums = glcm_in.sum(axis=(0, 1), keepdims=True)
    glcm_norm = np.divide(glcm_in, sums, out=np.zeros_like(glcm_in), where=sums > 0.0)

    glcm_feats: list[float] = []
    for d_idx in range(len(_GLCM_DISTANCES)):
        slice_d = glcm_norm[:, :, d_idx : d_idx + 1, :]
        for prop in _GLCM_PROPS:
            prop_vals = graycoprops(slice_d, prop)
            glcm_feats.append(float(np.mean(prop_vals)))

    # 3. Multiscale venation ridge energy, structure-tensor coherence & entropy (6).
    ridge_fine = np.maximum(
        cv2.morphologyEx(z_u8, cv2.MORPH_TOPHAT, _DISK_R2_U8),
        cv2.morphologyEx(z_u8, cv2.MORPH_BLACKHAT, _DISK_R2_U8),
    )
    ridge_coarse = np.maximum(
        cv2.morphologyEx(z_u8, cv2.MORPH_TOPHAT, _DISK_R5_U8),
        cv2.morphologyEx(z_u8, cv2.MORPH_BLACKHAT, _DISK_R5_U8),
    )
    rf_vals = ridge_fine[eroded_bool].astype(np.float64) / 255.0
    rc_vals = ridge_coarse[eroded_bool].astype(np.float64) / 255.0
    ven_fine_mean = float(rf_vals.mean())
    ven_coarse_mean = float(rc_vals.mean())
    ven_p90_ratio = float(np.percentile(rc_vals, 90) / (ven_coarse_mean + 1e-6))

    gx = cv2.Sobel(z_img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(z_img, cv2.CV_64F, 0, 1, ksize=3)
    gx_in = gx[eroded_bool]
    gy_in = gy[eroded_bool]
    grad_mag_mean = float(np.hypot(gx_in, gy_in).mean() / 255.0)

    jxx = float(np.mean(gx_in * gx_in))
    jyy = float(np.mean(gy_in * gy_in))
    jxy = float(np.mean(gx_in * gy_in))
    anisotropy = float(math.hypot(jxx - jyy, 2.0 * jxy) / max(1e-12, jxx + jyy))

    ent_hist, _ = np.histogram(z_u8[eroded_bool], bins=32, range=(0, 256))
    p = ent_hist.astype(np.float64) / max(1.0, float(ent_hist.sum()))
    p_nz = p[p > 0.0]
    entropy = float(-np.sum(p_nz * np.log2(p_nz)))

    return np.asarray(
        [
            *lbp_norm.tolist(),
            *glcm_feats,
            ven_fine_mean,
            ven_coarse_mean,
            ven_p90_ratio,
            grad_mag_mean,
            anisotropy,
            entropy,
        ],
        dtype=np.float64,
    )


def _extract_color_features(
    masked_bgr: np.ndarray,
    blade_crop_u8: np.ndarray,
    eroded_bool: np.ndarray,
) -> np.ndarray:
    """Extract 16 strictly intra-mask illumination-normalized color features."""
    bgr_in = masked_bgr[eroded_bool].astype(np.float64)
    b_ch = bgr_in[:, 0]
    g_ch = bgr_in[:, 1]
    r_ch = bgr_in[:, 2]

    rgb_sum = r_ch + g_ch + b_ch + 1e-6
    rn = r_ch / rgb_sum
    gn = g_ch / rgb_sum
    bn = b_ch / rgb_sum
    exg = 2.0 * gn - rn - bn
    grvi = (g_ch - r_ch) / (g_ch + r_ch + 1e-6)

    def _iqr(arr: np.ndarray) -> float:
        q25, q75 = np.percentile(arr, [25, 75])
        return float(q75 - q25)

    lab_crop = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    lab_in = lab_crop[eroded_bool]
    l_ch = lab_in[:, 0]
    da = lab_in[:, 1] - 128.0
    db = lab_in[:, 2] - 128.0
    chroma = np.hypot(da, db)
    chroma_over_l = chroma / (l_ch + 1.0)
    hue_cos = float(np.mean(da / (chroma + 1e-6)))
    hue_sin = float(np.mean(db / (chroma + 1e-6)))
    l_q25, l_q50, l_q75 = np.percentile(l_ch, [25, 50, 75])
    l_rel_iqr = float((l_q75 - l_q25) / (l_q50 + 1.0))

    # Spatial core-vs-margin differential strictly inside eroded blade.
    dist_map = cv2.distanceTransform(blade_crop_u8, cv2.DIST_L2, 5)
    d_in = dist_map[eroded_bool]
    d_med = float(np.median(d_in))
    core = d_in > d_med
    outer = ~core
    if np.any(core) and np.any(outer):
        core_margin_g = float(gn[core].mean() - gn[outer].mean())
        core_margin_grvi = float(grvi[core].mean() - grvi[outer].mean())
        core_margin_rel_l = float((l_ch[core].mean() - l_ch[outer].mean()) / (l_ch.mean() + 1.0))
    else:
        core_margin_g = 0.0
        core_margin_grvi = 0.0
        core_margin_rel_l = 0.0

    return np.asarray(
        [
            float(rn.mean()),
            float(gn.mean()),
            float(bn.mean()),
            float(gn.std()),
            float(exg.mean()),
            _iqr(exg),
            float(grvi.mean()),
            _iqr(grvi),
            float(chroma_over_l.mean()),
            _iqr(chroma_over_l),
            hue_cos,
            hue_sin,
            l_rel_iqr,
            core_margin_g,
            core_margin_grvi,
            core_margin_rel_l,
        ],
        dtype=np.float64,
    )


def extract_features_from_segmentation(
    image_bgr: np.ndarray,
    seg: SegmentationResult,
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Extract the 112-element float64 feature vector strictly inside ``seg`` masks."""
    cfg = config or FeatureConfig()
    shape_feats, _, main_contour, blade_area = _extract_shape_features(
        seg.full_leaf_mask, seg.blade_mask
    )
    margin_feats = _extract_margin_features(
        seg.blade_mask, main_contour, blade_area, cfg
    )

    prepared = _prepare_interior_crop(image_bgr, seg.blade_mask)
    if prepared is None:
        texture_feats = np.zeros(len(TEXTURE_FEATURE_NAMES), dtype=np.float64)
        color_feats = np.zeros(len(COLOR_FEATURE_NAMES), dtype=np.float64)
    else:
        masked_bgr, blade_crop_u8, eroded_bool = prepared
        texture_feats = _extract_texture_features(
            masked_bgr, blade_crop_u8, eroded_bool, cfg
        )
        color_feats = _extract_color_features(masked_bgr, blade_crop_u8, eroded_bool)

    vec = np.concatenate([shape_feats, margin_feats, texture_feats, color_feats]).astype(
        np.float64, copy=False
    )
    if vec.shape != (N_FEATURES,):
        raise RuntimeError(f"Expected {N_FEATURES} features, produced {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise RuntimeError("Non-finite feature value encountered during extraction.")
    return vec


def extract_leaf_features(
    source: Path | str | bytes | bytearray | np.ndarray,
    seg_config: SegmentationConfig | None = None,
    feat_config: FeatureConfig | None = None,
) -> tuple[np.ndarray, SegmentationResult]:
    """Unified single-image entry point used identically by training, CLI, and Streamlit."""
    bgr = decode_bgr_image(source)
    seg = segment_leaf(bgr, config=seg_config)
    vec = extract_features_from_segmentation(bgr, seg, config=feat_config)
    return vec, seg


def save_feature_cache(
    path: Path,
    X: np.ndarray,
    file_ids: np.ndarray,
    manifest_sha256: str,
    feature_names: Sequence[str] = FEATURE_NAMES,
    extractor_version: str = EXTRACTOR_VERSION,
) -> Path:
    """Save lossless float64 feature cache compatible with ``allow_pickle=False``."""
    X_f64 = np.asarray(X, dtype=np.float64)
    ids_i64 = np.asarray(file_ids, dtype=np.int64)
    names_u = np.asarray(list(feature_names), dtype="<U64")
    if X_f64.ndim != 2 or X_f64.shape != (len(ids_i64), len(names_u)):
        raise ValueError(
            f"Feature cache shape mismatch: X={X_f64.shape}, "
            f"file_ids={ids_i64.shape}, names={names_u.shape}"
        )
    if not np.all(np.isfinite(X_f64)):
        raise ValueError("Refusing to cache non-finite feature matrix.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X_f64,
        file_ids=ids_i64,
        feature_names=names_u,
        extractor_version=np.asarray(extractor_version, dtype="<U32"),
        manifest_sha256=np.asarray(manifest_sha256, dtype="<U64"),
    )
    return out_path


def load_feature_cache(
    path: Path,
    expected_manifest_sha256: str | None = None,
) -> dict[str, object]:
    """Load feature cache securely with ``allow_pickle=False`` and integrity checks."""
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Feature cache not found at {cache_path}. Run scripts/extract_features.py first."
        )

    with np.load(cache_path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float64)
        file_ids = np.asarray(data["file_ids"], dtype=np.int64)
        feature_names = tuple(str(x) for x in data["feature_names"].tolist())
        version = str(data["extractor_version"].item())
        manifest_sha = str(data["manifest_sha256"].item())

    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(
            f"Feature cache manifest SHA-256 mismatch: cache={manifest_sha}, "
            f"expected={expected_manifest_sha256}. Re-run scripts/extract_features.py."
        )
    if feature_names != FEATURE_NAMES:
        raise ValueError("Feature cache column schema does not match current FEATURE_NAMES.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Loaded feature cache contains NaN or Inf values.")

    return {
        "X": X,
        "file_ids": file_ids,
        "feature_names": feature_names,
        "extractor_version": version,
        "manifest_sha256": manifest_sha,
    }
