"""Unit tests for mask-isolated classical leaf feature extractors (Stage 2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.extractors import (  # noqa: E402
    ABLATION_PRESETS,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    MAX_IMAGE_BYTES,
    N_FEATURES,
    decode_bgr_image,
    extract_features_from_segmentation,
    extract_leaf_features,
    save_feature_cache,
    load_feature_cache,
    select_feature_indices,
)
from src.features.segmentation import SegmentationResult  # noqa: E402


def _make_seg_for_mask(blade_mask: np.ndarray, full_mask: np.ndarray | None = None) -> SegmentationResult:
    full = full_mask if full_mask is not None else blade_mask.copy()
    return SegmentationResult(
        full_leaf_mask=full,
        blade_mask=blade_mask,
        chart_mask=np.zeros_like(blade_mask),
        is_backlit=False,
        bg_lab=(205.0, 128.0, 128.0),
        foreground_ratio=float((full > 0).mean()),
        blade_ratio=float((blade_mask > 0).mean()),
        chart_suppressed_ratio=0.0,
    )


def _draw_textured_leaf(
    h: int = 400,
    w: int = 400,
    kind: str = "ellipse",
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), (210, 212, 208), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    if kind == "ellipse":
        cv2.ellipse(mask, (w // 2, h // 2), (95, 52), 0, 0, 360, 255, -1)
    elif kind == "compound3":
        for cx, cy in ((150, 150), (255, 190), (165, 255)):
            cv2.ellipse(mask, (cx, cy), (44, 28), 20, 0, 360, 255, -1)
    elif kind == "star_lobed":
        pts = []
        for i in range(10):
            ang = i * math.pi / 5.0
            rad = 115.0 if i % 2 == 0 else 42.0
            pts.append([int(w // 2 + rad * math.cos(ang)), int(h // 2 + rad * math.sin(ang))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    elif kind == "asymmetric_base":
        cv2.ellipse(mask, (w // 2, h // 2), (95, 50), 0, 0, 360, 255, -1)
        # Add an oblique lobe on one side of the leaf base (like Ulmus).
        cv2.circle(mask, (w // 2 - 58, h // 2 + 34), 38, 255, -1)

    # Paint green leaf tissue with subtle vein texture strictly inside mask.
    noise = rng.integers(-12, 13, size=(h, w), dtype=np.int16)
    g_base = np.clip(112 + noise, 40, 200).astype(np.uint8)
    r_base = np.clip(52 + noise // 2, 20, 160).astype(np.uint8)
    b_base = np.clip(40 + noise // 2, 15, 140).astype(np.uint8)
    leaf_bgr = np.stack([b_base, g_base, r_base], axis=-1)
    img[mask > 0] = leaf_bgr[mask > 0]
    return img, mask


def test_feature_schema_and_ablation_presets() -> None:
    assert N_FEATURES == 112
    assert len(set(FEATURE_NAMES)) == N_FEATURES
    assert len(FEATURE_GROUPS["shape"]) == 26
    assert len(FEATURE_GROUPS["margin"]) == 44
    assert len(FEATURE_GROUPS["texture"]) == 26
    assert len(FEATURE_GROUPS["color"]) == 16

    assert len(select_feature_indices("shape_only")) == 26
    assert len(select_feature_indices("shape_margin")) == 70
    assert len(select_feature_indices("shape_margin_texture")) == 96
    assert len(select_feature_indices("color_only")) == 16
    assert len(select_feature_indices("all_features")) == 112

    with pytest.raises(ValueError):
        select_feature_indices("nonexistent_preset")


def test_botanical_discriminability_on_synthetic_morphologies() -> None:
    name_to_idx = {n: i for i, n in enumerate(FEATURE_NAMES)}

    img_ell, m_ell = _draw_textured_leaf(kind="ellipse")
    img_cmp, m_cmp = _draw_textured_leaf(kind="compound3")
    img_lob, m_lob = _draw_textured_leaf(kind="star_lobed")
    img_asy, m_asy = _draw_textured_leaf(kind="asymmetric_base")

    f_ell = extract_features_from_segmentation(img_ell, _make_seg_for_mask(m_ell))
    f_cmp = extract_features_from_segmentation(img_cmp, _make_seg_for_mask(m_cmp))
    f_lob = extract_features_from_segmentation(img_lob, _make_seg_for_mask(m_lob))
    f_asy = extract_features_from_segmentation(img_asy, _make_seg_for_mask(m_asy))

    for f in (f_ell, f_cmp, f_lob, f_asy):
        assert f.dtype == np.float64
        assert f.shape == (N_FEATURES,)
        assert np.all(np.isfinite(f))

    # Compound 3-leaflet leaf vs simple ellipse.
    assert f_cmp[name_to_idx["shape_n_blade_components"]] == 3.0
    assert f_ell[name_to_idx["shape_n_blade_components"]] == 1.0
    assert f_cmp[name_to_idx["shape_largest_leaflet_area_share"]] < 0.50

    # Deeply lobed star leaf vs smooth ellipse: lower solidity, deeper defects.
    assert f_lob[name_to_idx["shape_solidity"]] < f_ell[name_to_idx["shape_solidity"]] - 0.30
    assert f_lob[name_to_idx["margin_defect_deep_count"]] >= 4.0
    assert f_ell[name_to_idx["margin_defect_deep_count"]] == 0.0

    # Oblique asymmetric base vs symmetric ellipse.
    assert f_asy[name_to_idx["shape_bilateral_asymmetry"]] > f_ell[name_to_idx["shape_bilateral_asymmetry"]] + 0.05


def test_90_degree_rotation_invariance_and_degenerate_mask_safety() -> None:
    img, mask = _draw_textured_leaf(h=360, w=360, kind="star_lobed")
    f0 = extract_features_from_segmentation(img, _make_seg_for_mask(mask))

    img_90 = np.rot90(img, k=1).copy()
    mask_90 = np.rot90(mask, k=1).copy()
    f90 = extract_features_from_segmentation(img_90, _make_seg_for_mask(mask_90))

    # Shape, margin, color, and rotation-invariant texture should stay tightly aligned under 90-deg rotation.
    shape_idx = select_feature_indices("shape_only")
    color_idx = select_feature_indices("color_only")
    assert float(np.max(np.abs(f0[shape_idx] - f90[shape_idx]))) < 1e-2
    assert float(np.max(np.abs(f0[color_idx] - f90[color_idx]))) < 1e-6

    # Empty mask should safely return finite all-zero vector without crashing.
    empty = np.zeros_like(mask)
    f_empty = extract_features_from_segmentation(img, _make_seg_for_mask(empty))
    assert np.all(f_empty == 0.0)


def test_decode_bgr_security_caps_and_cache_allow_pickle_false(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safety limit"):
        decode_bgr_image(b"x" * (MAX_IMAGE_BYTES + 1))

    with pytest.raises(ValueError, match="Empty image"):
        decode_bgr_image(b"")

    X = np.ones((4, N_FEATURES), dtype=np.float64)
    ids = np.array([10, 11, 12, 13], dtype=np.int64)
    cache_file = save_feature_cache(
        tmp_path / "test_cache.npz",
        X=X,
        file_ids=ids,
        manifest_sha256="abc123",
    )
    loaded = load_feature_cache(cache_file, expected_manifest_sha256="abc123")
    assert np.array_equal(loaded["X"], X)
    assert np.array_equal(loaded["file_ids"], ids)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_feature_cache(cache_file, expected_manifest_sha256="wrong_hash")
