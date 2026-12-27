"""Strict training-serving parity & zero-background-leakage tests (ADR-03).

Locks ``max_abs_diff == 0.0`` across:
  1. Cached batch feature matrix (``leaf_features.npz``) vs live single-image CLI path
  2. File path loading vs raw uploaded bytes (Streamlit ``file_uploader``)
  3. Original background vs randomized rainbow noise outside ``full_leaf_mask``
  4. Repeated multi-call deterministic execution
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_LEAFSNAP_ROOT,
    FEATURES_CACHE_PATH,
    SPLIT_MANIFEST_PATH,
)
from src.data.splits import (  # noqa: E402
    compute_manifest_sha256,
    get_train_df,
    load_split_manifest,
)
from src.features.extractors import (  # noqa: E402
    extract_features_from_segmentation,
    extract_leaf_features,
    load_feature_cache,
)
from src.features.segmentation import segment_leaf  # noqa: E402


def _make_synthetic_leaf_jpeg(tmp_path: Path) -> Path:
    img = np.full((520, 620, 3), (206, 210, 207), dtype=np.uint8)
    cv2.ellipse(img, (260, 240), (92, 60), -18, 0, 360, (44, 112, 58), -1)
    cv2.line(img, (180, 215), (105, 175), (48, 72, 54), 3)
    # Include right/bottom calibration bars to test full segmentation + extraction path.
    img[60:, 530:] = (45, 45, 195)
    img[455:, 40:525] = (35, 35, 35)
    out = tmp_path / "synthetic_leaf.jpg"
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    out.write_bytes(enc.tobytes())
    return out


def test_path_vs_raw_bytes_vs_bgr_array_exact_parity(tmp_path: Path) -> None:
    jpg_path = _make_synthetic_leaf_jpeg(tmp_path)
    raw_bytes = jpg_path.read_bytes()
    bgr_arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr_arr is not None

    x_path, seg_path = extract_leaf_features(jpg_path)
    x_bytes, seg_bytes = extract_leaf_features(raw_bytes)
    x_arr, seg_arr = extract_leaf_features(bgr_arr)
    x_repeat, _ = extract_leaf_features(jpg_path)

    assert float(np.max(np.abs(x_path - x_bytes))) == 0.0
    assert float(np.max(np.abs(x_path - x_arr))) == 0.0
    assert float(np.max(np.abs(x_path - x_repeat))) == 0.0
    assert np.array_equal(seg_path.blade_mask, seg_bytes.blade_mask)
    assert np.array_equal(seg_path.blade_mask, seg_arr.blade_mask)


def test_zero_background_pixel_dependency_outside_mask(tmp_path: Path) -> None:
    jpg_path = _make_synthetic_leaf_jpeg(tmp_path)
    bgr = cv2.imdecode(np.frombuffer(jpg_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None
    seg = segment_leaf(bgr)
    assert seg.blade_ratio > 0.01

    f_orig = extract_features_from_segmentation(bgr, seg)

    # Overwrite EVERY pixel outside full_leaf_mask with wild random RGB noise.
    rng = np.random.default_rng(12345)
    bgr_noisy_bg = bgr.copy()
    outside = seg.full_leaf_mask == 0
    bgr_noisy_bg[outside] = rng.integers(0, 256, size=(int(outside.sum()), 3), dtype=np.uint8)

    f_noisy = extract_features_from_segmentation(bgr_noisy_bg, seg)
    assert float(np.max(np.abs(f_orig - f_noisy))) == 0.0


def test_real_leafsnap_zero_background_dependency_and_cache_parity() -> None:
    if not (
        SPLIT_MANIFEST_PATH.is_file()
        and (DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt").is_file()
    ):
        pytest.skip("Local Leafsnap dataset or split_manifest.csv not present.")

    manifest_df = load_split_manifest(
        SPLIT_MANIFEST_PATH, leafsnap_root=DEFAULT_LEAFSNAP_ROOT, verify_files=False
    )
    train_df = get_train_df(manifest_df)
    # Pick 5 diverse train images (1 per genus).
    sample_rows = train_df.groupby("genus", sort=True).first().reset_index()

    rng = np.random.default_rng(42)
    for _, row in sample_rows.iterrows():
        img_path = Path(row["image_abs_path"])
        raw_bytes = img_path.read_bytes()
        x_path, seg = extract_leaf_features(img_path)
        x_bytes, _ = extract_leaf_features(raw_bytes)
        assert float(np.max(np.abs(x_path - x_bytes))) == 0.0

        # Zero background dependency on real Leafsnap images (incl. KODAK charts!).
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None
        bgr_corrupt_bg = bgr.copy()
        outside = seg.full_leaf_mask == 0
        bgr_corrupt_bg[outside] = rng.integers(
            0, 256, size=(int(outside.sum()), 3), dtype=np.uint8
        )
        f_corrupt = extract_features_from_segmentation(bgr_corrupt_bg, seg)
        assert float(np.max(np.abs(x_path - f_corrupt))) == 0.0

    # If the local float64 feature cache has been generated, enforce bit-for-bit cache parity.
    if FEATURES_CACHE_PATH.is_file():
        expected_sha = compute_manifest_sha256(SPLIT_MANIFEST_PATH)
        cache = load_feature_cache(FEATURES_CACHE_PATH, expected_manifest_sha256=expected_sha)
        X_cache = cache["X"]
        id_to_row = {int(fid): i for i, fid in enumerate(cache["file_ids"].tolist())}
        for _, row in sample_rows.iterrows():
            fid = int(row["file_id"])
            x_live, _ = extract_leaf_features(Path(row["image_abs_path"]))
            assert float(np.max(np.abs(X_cache[id_to_row[fid]] - x_live))) == 0.0
