"""Unit and smoke tests for classical OpenCV leaf segmentation (ADR-03)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_LEAFSNAP_ROOT  # noqa: E402
from src.features.segmentation import (  # noqa: E402
    align_official_mask,
    classify_official_mask,
    compute_binary_mask_metrics,
    segment_leaf,
)


def _make_synthetic_lab_image(
    h: int = 680,
    w: int = 800,
    include_charts: bool = True,
    leaf_center: tuple[int, int] = (340, 310),
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic lab-style BGR image + ground-truth blade mask."""
    img = np.full((h, w, 3), (205, 210, 206), dtype=np.uint8)
    gt_blade = np.zeros((h, w), dtype=np.uint8)

    # Synthetic oval green leaf blade + thin petiole.
    cv2.ellipse(img, leaf_center, (95, 65), -15, 0, 360, (42, 108, 56), -1)
    cv2.ellipse(gt_blade, leaf_center, (95, 65), -15, 0, 360, 255, -1)
    cv2.line(img, (leaf_center[0] - 85, leaf_center[1] - 20), (leaf_center[0] - 180, leaf_center[1] - 60), (48, 72, 52), 3)

    if include_charts:
        # Right KODAK color control patches strip touching right border.
        chart_x = int(0.84 * w)
        colors = [(180, 70, 50), (220, 200, 40), (60, 170, 70), (30, 220, 230), (50, 50, 210), (160, 40, 190), (45, 45, 45)]
        step_h = (h - 80) // len(colors)
        for i, col in enumerate(colors):
            y0 = 80 + i * step_h
            img[y0 : min(h, y0 + step_h), chart_x:] = col
        # Bottom KODAK grayscale step wedge touching bottom border.
        bot_y = int(0.85 * h)
        for i in range(10):
            x0 = int(0.08 * w) + i * int(0.072 * w)
            val = 20 + i * 20
            img[bot_y:, x0 : min(chart_x - 4, x0 + int(0.072 * w))] = (val, val, val)

    return img, gt_blade


def test_synthetic_lab_segmentation_removes_charts_and_achieves_high_iou() -> None:
    img, gt_blade = _make_synthetic_lab_image(include_charts=True)
    res = segment_leaf(img)

    metrics = compute_binary_mask_metrics(res.blade_mask, gt_blade)
    assert metrics["iou"] > 0.94
    assert res.chart_suppressed_ratio > 0.15

    # Verify zero leakage into right/bottom chart borders.
    chart_zone = np.zeros(img.shape[:2], dtype=bool)
    chart_zone[:, int(0.84 * img.shape[1]) :] = True
    chart_zone[int(0.85 * img.shape[0]) :, :] = True
    assert int(np.logical_and(res.blade_mask > 0, chart_zone).sum()) == 0


def test_compound_three_leaflet_preservation_and_petiole_removal() -> None:
    h, w = 680, 800
    img = np.full((h, w, 3), (205, 210, 206), dtype=np.uint8)
    gt_blade = np.zeros((h, w), dtype=np.uint8)

    centers = [(320, 260), (430, 310), (310, 380)]
    for cx, cy in centers:
        cv2.ellipse(img, (cx, cy), (52, 34), 20, 0, 360, (45, 110, 58), -1)
        cv2.ellipse(gt_blade, (cx, cy), (52, 34), 20, 0, 360, 255, -1)
    # Thin petiole connecting to upper-left.
    cv2.line(img, (340, 310), (210, 210), (50, 70, 55), 3)

    res = segment_leaf(img)
    metrics = compute_binary_mask_metrics(res.blade_mask, gt_blade)
    assert metrics["iou"] > 0.90
    # Ensure all 3 leaflet centers remain active in blade_mask.
    for cx, cy in centers:
        assert res.blade_mask[cy, cx] == 255


def test_clean_user_photo_without_charts_is_not_blindly_cropped() -> None:
    # Place leaf near x = 0.86*W where a hardcoded crop would chop it off.
    img, gt_blade = _make_synthetic_lab_image(include_charts=False, leaf_center=(650, 320))
    res = segment_leaf(img)

    assert res.chart_suppressed_ratio == 0.0
    metrics = compute_binary_mask_metrics(res.blade_mask, gt_blade)
    assert metrics["iou"] > 0.94


def test_segmentation_determinism_and_input_validation() -> None:
    img, _ = _make_synthetic_lab_image(include_charts=True)
    res1 = segment_leaf(img)
    res2 = segment_leaf(img)
    assert np.array_equal(res1.full_leaf_mask, res2.full_leaf_mask)
    assert np.array_equal(res1.blade_mask, res2.blade_mask)
    assert np.array_equal(res1.chart_mask, res2.chart_mask)

    with pytest.raises(ValueError):
        segment_leaf(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        segment_leaf(np.zeros((64, 64), dtype=np.uint8))


def test_official_mask_alignment_and_forensic_classification() -> None:
    empty = np.zeros((600, 700), dtype=np.uint8)
    assert classify_official_mask(empty) == "empty_zero"

    chart_only = np.zeros((600, 700), dtype=np.uint8)
    chart_only[100:500, 610:670] = 255
    assert classify_official_mask(chart_only) == "chart_or_border_artifact"

    valid = np.zeros((600, 700), dtype=np.uint8)
    cv2.circle(valid, (300, 280), 90, 255, -1)
    assert classify_official_mask(valid) == "valid_solid_leaf_gt"

    aligned = align_official_mask(valid, (686, 800))
    assert aligned.shape == (686, 800)
    assert set(np.unique(aligned).tolist()) == {0, 255}


@pytest.mark.parametrize(
    "rel_path",
    [
        "dataset/images/lab/ulmus_parvifolia/wb1139-01-1.jpg",
        "dataset/images/lab/acer_negundo/pi2025-01-1.jpg",
        "dataset/images/lab/acer_griseum/ny1010-01-1.jpg",
        "dataset/images/lab/acer_rubrum/pi2611-03-1.jpg",
    ],
)
def test_local_leafsnap_edge_cases_smoke(rel_path: str) -> None:
    img_path = DEFAULT_LEAFSNAP_ROOT / rel_path
    if not img_path.is_file():
        pytest.skip(f"Local sample image not present: {img_path}")

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    assert bgr is not None
    res = segment_leaf(bgr)
    assert res.blade_ratio > 0.004
    ih, iw = bgr.shape[:2]
    chart_zone = np.zeros((ih, iw), dtype=bool)
    chart_zone[:, int(0.84 * iw) :] = True
    chart_zone[int(0.87 * ih) :, :] = True
    leak = float(np.logical_and(res.blade_mask > 0, chart_zone).sum()) / float((res.blade_mask > 0).sum())
    assert leak < 0.01
