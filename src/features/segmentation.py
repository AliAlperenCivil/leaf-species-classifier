"""Classical OpenCV leaf segmentation core and Stage-0 reference-mask utilities.

Shared identically across training scripts, CLI inference, and Streamlit demo
to enforce zero training-serving skew (ADR-03). Uses strictly image pixels
with zero dataset metadata or filename hints.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationConfig:
    """Resolution-independent hyperparameters for classical OpenCV leaf segmentation."""

    backlit_l_threshold: float = 232.0
    frontlit_chroma_weight: float = 1.8
    backlit_chroma_weight: float = 0.8
    otsu_scale: float = 0.65
    frontlit_min_score: float = 16.0
    backlit_min_score: float = 28.0
    close_kernel_size: int = 5
    min_component_area_frac: float = 0.0004
    border_reject_max_area_frac: float = 0.02
    compound_leaflet_min_rel_area: float = 0.08
    compound_leaflet_max_norm_dist: float = 0.38
    petiole_open_radius_frac: float = 0.012
    # Border calibration chart detection bounds (only triggered when border bars exist)
    right_chart_detect_start_frac: float = 0.85
    right_chart_search_min_frac: float = 0.74
    right_chart_search_max_frac: float = 0.92
    bottom_chart_detect_start_frac: float = 0.86
    bottom_chart_search_min_frac: float = 0.73
    bottom_chart_search_max_frac: float = 0.95
    chart_score_threshold: float = 18.0
    chart_detect_min_occupancy: float = 0.22
    chart_pad_frac: float = 0.008


@dataclass(frozen=True)
class SegmentationResult:
    """Outputs of classical OpenCV leaf segmentation for a single BGR image."""

    full_leaf_mask: np.ndarray
    blade_mask: np.ndarray
    chart_mask: np.ndarray
    is_backlit: bool
    bg_lab: tuple[float, float, float]
    foreground_ratio: float
    blade_ratio: float
    chart_suppressed_ratio: float


def _validate_bgr_image(image_bgr: np.ndarray) -> tuple[int, int]:
    if not isinstance(image_bgr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray image, got {type(image_bgr).__name__}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) BGR image, got shape {image_bgr.shape}")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image dtype, got {image_bgr.dtype}")
    h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    if h < 16 or w < 16:
        raise ValueError(f"Image too small for segmentation: {(h, w)}")
    return h, w


def _estimate_background_lab(lab: np.ndarray) -> np.ndarray:
    """Estimate neutral background CIE Lab color from upper-left clean margin strips."""
    h, w = lab.shape[:2]
    top_strip = lab[
        max(0, int(0.02 * h)) : max(2, int(0.10 * h)),
        max(0, int(0.05 * w)) : max(2, int(0.70 * w)),
    ].reshape(-1, 3)
    left_strip = lab[
        max(0, int(0.05 * h)) : max(2, int(0.72 * h)),
        max(0, int(0.02 * w)) : max(2, int(0.10 * w)),
    ].reshape(-1, 3)
    samples = np.vstack([top_strip, left_strip])
    l_median = float(np.percentile(samples[:, 0], 50))
    bright_half = samples[samples[:, 0] >= l_median]
    return np.median(bright_half, axis=0).astype(np.float32)


def _detect_calibration_charts(
    score: np.ndarray,
    hsv_s: np.ndarray,
    config: SegmentationConfig,
) -> np.ndarray:
    """Detect border-anchored right/bottom calibration charts without cropping clean photos."""
    h, w = score.shape[:2]
    chart_mask = np.zeros((h, w), dtype=np.uint8)
    pad_x = max(4, int(round(config.chart_pad_frac * w)))
    pad_y = max(4, int(round(config.chart_pad_frac * h)))

    # 1. Right border KODAK Color Control Patches + top-right plastic ruler.
    right_probe = score[:, int(config.right_chart_detect_start_frac * w) :]
    right_sat_probe = hsv_s[:, int(0.84 * w) :]
    has_right_chart = (
        float((right_probe > config.chart_score_threshold).mean())
        > config.chart_detect_min_occupancy
        or float((right_sat_probe > 60).mean()) > 0.12
    )

    x_limit = w
    if has_right_chart:
        xs0 = int(config.right_chart_search_min_frac * w)
        xs1 = int(config.right_chart_search_max_frac * w)
        # Scan leftwards from xs1 to find the continuous right-anchored chart strip.
        col_occ = (score[:, xs0:xs1] > config.chart_score_threshold).mean(axis=0)
        # Require a sustained vertical column occupancy (> 0.30 of image height).
        x_cut = int(0.82 * w)
        active = np.where(col_occ > 0.30)[0]
        if active.size > 0:
            # Walk left from the rightmost active column, allowing small 4-px white-patch gaps.
            idx = int(active[-1])
            gap = 0
            best_left = idx
            while idx >= 0:
                if col_occ[idx] > 0.25:
                    best_left = idx
                    gap = 0
                else:
                    gap += 1
                    if gap > max(4, int(0.012 * w)):
                        break
                idx -= 1
            x_cut = xs0 + best_left

        x_cut = max(xs0, x_cut - pad_x)
        chart_mask[:, x_cut:] = 255
        # Also suppress slight horizontal protrusion of the top-right ruler (y < 18% H).
        ruler_x = max(xs0, x_cut - int(0.025 * w))
        top_right_band = score[: int(0.18 * h), ruler_x:x_cut]
        if top_right_band.size > 0 and float((top_right_band > 15.0).mean()) > 0.08:
            chart_mask[: int(0.18 * h), ruler_x:x_cut] = 255
        x_limit = x_cut

    # 2. Bottom border KODAK Gray Scale step wedge (handles both ~12% ny/wb and ~21% pi cards).
    bot_probe = score[int(config.bottom_chart_detect_start_frac * h) :, :x_limit]
    has_bottom_chart = (
        bot_probe.size > 0
        and float((bot_probe > config.chart_score_threshold).mean())
        > config.chart_detect_min_occupancy
    )
    if has_bottom_chart:
        ys0 = int(config.bottom_chart_search_min_frac * h)
        ys1 = int(config.bottom_chart_search_max_frac * h)
        x_left = int(0.04 * w)
        x_right = max(x_left + 10, x_limit)
        row_occ = (
            score[ys0:ys1, x_left:x_right] > config.chart_score_threshold
        ).mean(axis=1)

        # Scan UPWARD from the bottom border so a low-hanging leaf tip above the gap is not cut.
        y_cut = int(0.84 * h)
        active_rows = np.where(row_occ > 0.32)[0]
        if active_rows.size > 0:
            idx = int(active_rows[-1])
            gap = 0
            best_top = idx
            max_gap = max(6, int(0.015 * h))
            while idx >= 0:
                if row_occ[idx] > 0.28:
                    best_top = idx
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap:
                        break
                idx -= 1
            y_cut = ys0 + best_top

        y_cut = max(ys0, y_cut - pad_y)
        chart_mask[y_cut:, :] = 255

    return chart_mask


def _fill_internal_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill internal holes safely using a 1-px zero-padded flood fill."""
    padded = cv2.copyMakeBorder(
        binary_mask, 1, 1, 1, 1, borderType=cv2.BORDER_CONSTANT, value=0
    )
    flood = padded.copy()
    ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(binary_mask, holes)


def segment_leaf(
    image_bgr: np.ndarray,
    config: SegmentationConfig | None = None,
) -> SegmentationResult:
    """Segment a leaf from a BGR image using purely classical OpenCV operations.

    Produces both ``full_leaf_mask`` (lamina + petiole) and ``blade_mask``
    (thin petiole removed via morphological opening while preserving compound
    leaflets such as *Acer griseum* and *Acer negundo*).
    """
    cfg = config or SegmentationConfig()
    h, w = _validate_bgr_image(image_bgr)
    total_pixels = float(h * w)

    # Slight 3x3 Gaussian denoise reduces JPEG block noise without blurring fine margin teeth.
    blurred = cv2.GaussianBlur(image_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_s = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]

    bg_lab = _estimate_background_lab(lab)
    is_backlit = bool(bg_lab[0] > cfg.backlit_l_threshold)

    dl = np.maximum(0.0, bg_lab[0] - lab[:, :, 0])
    dab = np.hypot(lab[:, :, 1] - bg_lab[1], lab[:, :, 2] - bg_lab[2])
    chroma_w = cfg.backlit_chroma_weight if is_backlit else cfg.frontlit_chroma_weight
    score = dl + chroma_w * dab

    chart_mask = _detect_calibration_charts(score, hsv_s, cfg)
    valid_arena = chart_mask == 0

    arena_scores = np.clip(score[valid_arena], 0.0, 255.0).astype(np.uint8)
    if arena_scores.size == 0:
        empty = np.zeros((h, w), dtype=np.uint8)
        return SegmentationResult(
            full_leaf_mask=empty,
            blade_mask=empty.copy(),
            chart_mask=chart_mask,
            is_backlit=is_backlit,
            bg_lab=(float(bg_lab[0]), float(bg_lab[1]), float(bg_lab[2])),
            foreground_ratio=0.0,
            blade_ratio=0.0,
            chart_suppressed_ratio=float((chart_mask > 0).mean()),
        )

    otsu_thresh, _ = cv2.threshold(
        arena_scores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    min_floor = cfg.backlit_min_score if is_backlit else cfg.frontlit_min_score
    threshold = max(float(otsu_thresh) * cfg.otsu_scale, min_floor)
    raw_fg = ((score >= threshold) & valid_arena).astype(np.uint8) * 255

    k_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.close_kernel_size, cfg.close_kernel_size)
    )
    closed = cv2.morphologyEx(raw_fg, cv2.MORPH_CLOSE, k_close)

    # Connected component filtering: remove dust & small border slivers, preserve compound leaflets.
    min_area = max(25, int(round(cfg.min_component_area_frac * total_pixels)))
    border_reject_max_area = int(round(cfg.border_reject_max_area_frac * total_pixels))
    chart_dilated = (
        cv2.dilate(chart_mask, np.ones((5, 5), dtype=np.uint8)) > 0
        if np.any(chart_mask)
        else np.zeros((h, w), dtype=bool)
    )

    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    candidates: list[tuple[int, int, np.ndarray, bool]] = []
    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        touches_outer = (x0 <= 1) or (y0 <= 1) or (x0 + cw >= w - 1) or (y0 + ch >= h - 1)
        touches_chart = bool(np.any(chart_dilated[y0 : y0 + ch, x0 : x0 + cw] & (labels[y0 : y0 + ch, x0 : x0 + cw] == cid)))
        if (touches_outer or touches_chart) and area < border_reject_max_area:
            continue
        candidates.append((area, cid, centroids[cid], touches_outer or touches_chart))

    full_leaf_mask = np.zeros((h, w), dtype=np.uint8)
    if candidates:
        # Prefer interior (non-border-touching) leaf candidates as primary anchor when available.
        interior = [c for c in candidates if not c[3]]
        pool = interior if interior else candidates
        pool.sort(key=lambda item: item[0], reverse=True)
        main_area, main_cid, main_centroid, _ = pool[0]

        for area, cid, centroid, touches_edge in candidates:
            if cid == main_cid:
                full_leaf_mask[labels == cid] = 255
                continue
            if touches_edge:
                continue
            norm_dist = float(
                np.hypot(
                    (centroid[0] - main_centroid[0]) / w,
                    (centroid[1] - main_centroid[1]) / h,
                )
            )
            if (
                area >= cfg.compound_leaflet_min_rel_area * main_area
                and norm_dist <= cfg.compound_leaflet_max_norm_dist
            ):
                full_leaf_mask[labels == cid] = 255

        full_leaf_mask = _fill_internal_holes(full_leaf_mask)

    # Blade mask: strip thin petiole with morphological opening while keeping compound leaflets.
    open_k = max(5, int(round(min(h, w) * cfg.petiole_open_radius_frac)))
    if open_k % 2 == 0:
        open_k += 1
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    opened = cv2.morphologyEx(full_leaf_mask, cv2.MORPH_OPEN, k_open)

    n_open, open_labels, open_stats, _ = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    if n_open > 1:
        max_open_area = max(int(open_stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_open))
        blade_mask = np.zeros((h, w), dtype=np.uint8)
        for i in range(1, n_open):
            if int(open_stats[i, cv2.CC_STAT_AREA]) >= cfg.compound_leaflet_min_rel_area * max_open_area:
                blade_mask[open_labels == i] = 255
        blade_mask = _fill_internal_holes(blade_mask)
    else:
        blade_mask = full_leaf_mask.copy()

    return SegmentationResult(
        full_leaf_mask=full_leaf_mask,
        blade_mask=blade_mask,
        chart_mask=chart_mask,
        is_backlit=is_backlit,
        bg_lab=(float(bg_lab[0]), float(bg_lab[1]), float(bg_lab[2])),
        foreground_ratio=float((full_leaf_mask > 0).mean()),
        blade_ratio=float((blade_mask > 0).mean()),
        chart_suppressed_ratio=float((chart_mask > 0).mean()),
    )


def align_official_mask(official_mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize Leafsnap's 700-px official binary mask to the 800-px image frame."""
    target_h, target_w = target_hw
    if official_mask.ndim == 3:
        official_mask = cv2.cvtColor(official_mask, cv2.COLOR_BGR2GRAY)
    if official_mask.shape[:2] != (target_h, target_w):
        aligned = cv2.resize(
            official_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST
        )
    else:
        aligned = official_mask
    return ((aligned > 0).astype(np.uint8)) * 255


def classify_official_mask(official_mask: np.ndarray) -> str:
    """Classify an official Leafsnap segmented/lab/ mask into forensic quality categories.

    Categories:
        - ``empty_zero``: Completely black (0 foreground pixels).
        - ``chart_or_border_artifact``: Majority of pixels lie in right/bottom KODAK chart zone.
        - ``tiny_or_fragmented_vein``: Tiny dust (<0.2% area) or skeletonized vein fragments.
        - ``valid_solid_leaf_gt``: Clean, solid leaf blade ground-truth mask.
    """
    if official_mask.ndim == 3:
        official_mask = cv2.cvtColor(official_mask, cv2.COLOR_BGR2GRAY)
    fg = official_mask > 0
    area_frac = float(fg.mean())
    if area_frac == 0.0:
        return "empty_zero"
    if area_frac < 0.002:
        return "tiny_or_fragmented_vein"

    mh, mw = official_mask.shape[:2]
    ys, xs = np.where(fg)
    xn = xs / float(mw)
    yn = ys / float(mh)

    in_central_arena = (xn < 0.80) & (yn < 0.78)
    if float(in_central_arena.mean()) < 0.50:
        return "chart_or_border_artifact"
    if float((xn > 0.84).mean()) > 0.05 or float((yn > 0.88).mean()) > 0.05:
        return "chart_or_border_artifact"

    # Detect skeletonized backlit vein-only failures (e.g. wb1187-04-4.png).
    mask_u8 = (fg.astype(np.uint8)) * 255
    num_cc, _, _, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_pts = np.vstack(contours)
        hull_area = float(cv2.contourArea(cv2.convexHull(all_pts)))
        solidity = float(fg.sum()) / max(1.0, hull_area)
        if solidity < 0.35 and (num_cc - 1) >= 15:
            return "tiny_or_fragmented_vein"

    return "valid_solid_leaf_gt"


def compute_binary_mask_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> dict[str, float]:
    """Compute IoU, Dice, Precision, and Recall between two aligned binary masks."""
    pred = pred_mask > 0
    gt = gt_mask > 0
    inter = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    pred_sum = float(pred.sum())
    gt_sum = float(gt.sum())

    if union == 0.0:
        return {"iou": 1.0, "dice": 1.0, "precision": 1.0, "recall": 1.0}

    iou = inter / union
    dice = (2.0 * inter) / max(1.0, pred_sum + gt_sum)
    precision = inter / pred_sum if pred_sum > 0.0 else 0.0
    recall = inter / gt_sum if gt_sum > 0.0 else 0.0
    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }
