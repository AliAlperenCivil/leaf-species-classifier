"""End-to-end tests for shared LeafInferenceEngine, CLI predict.py, and headless Streamlit AppTest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import predict as predict_cli  # noqa: E402
from src.config import (  # noqa: E402
    CHAMPION_MODEL_FILENAME,
    DEFAULT_LEAFSNAP_ROOT,
    MODEL_CARD_PATH,
    MODELS_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.data.splits import load_split_manifest  # noqa: E402
from src.pipeline import LeafInferenceEngine  # noqa: E402


def _require_trained_artifacts() -> None:
    if not (MODEL_CARD_PATH.is_file() and (MODELS_DIR / CHAMPION_MODEL_FILENAME).is_file()):
        pytest.skip("Local trained model artifacts not present; run scripts/train_final_and_eval_test.py first.")


def _make_synthetic_leaf_jpg(tmp_path: Path) -> Path:
    img = np.full((520, 620, 3), (208, 212, 209), dtype=np.uint8)
    cv2.ellipse(img, (260, 240), (96, 62), -15, 0, 360, (42, 114, 56), -1)
    cv2.line(img, (175, 215), (105, 178), (50, 74, 56), 3)
    img[60:, 530:] = (45, 45, 195)
    img[455:, 40:525] = (35, 35, 35)
    out = tmp_path / "synth_leaf.jpg"
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    out.write_bytes(enc.tobytes())
    return out


def test_inference_engine_cli_path_vs_streamlit_bytes_exact_zero_diff(tmp_path: Path) -> None:
    _require_trained_artifacts()
    jpg_path = _make_synthetic_leaf_jpg(tmp_path)
    raw_bytes = jpg_path.read_bytes()

    for key in ("primary_hierarchical", "colorfree_hierarchical", "matched_flat_baseline"):
        engine = LeafInferenceEngine.from_model_card(
            artifact_key=key, model_card_path=MODEL_CARD_PATH, models_dir=MODELS_DIR
        )
        p_path = engine.predict_image(jpg_path, top_k=5, include_visuals=True)
        p_bytes = engine.predict_image(raw_bytes, top_k=5, include_visuals=False)

        assert float(np.max(np.abs(p_path.feature_vector - p_bytes.feature_vector))) == 0.0
        assert float(np.max(np.abs(p_path.species_proba - p_bytes.species_proba))) == 0.0
        assert p_path.top1_species == p_bytes.top1_species
        assert len(p_path.top_k_species) == 5
        assert len(p_path.genus_ranking) == 5
        assert p_path.visuals_rgb is not None
        assert set(p_path.visuals_rgb.keys()) == {"original_rgb", "overlay_rgb", "isolated_blade_rgb"}

        if engine.is_hierarchical:
            p_hard = engine.predict_image(raw_bytes, top_k=5, routing="hard")
            assert p_hard.routing == "hard"
            assert abs(float(p_hard.species_proba.sum()) - 1.0) < 1e-9


def test_inference_engine_flags_blank_non_leaf_image_with_warning(tmp_path: Path) -> None:
    _require_trained_artifacts()
    blank = np.full((320, 320, 3), 245, dtype=np.uint8)
    ok, enc = cv2.imencode(".png", blank)
    assert ok

    engine = LeafInferenceEngine.from_model_card(
        artifact_key="primary_hierarchical", model_card_path=MODEL_CARD_PATH, models_dir=MODELS_DIR
    )
    pred = engine.predict_image(enc.tobytes(), top_k=3)
    assert pred.is_valid_leaf_mask is False
    assert pred.low_confidence_warning is True
    assert "tiny_or_empty_leaf_mask" in pred.warning_reasons


def test_predict_cli_json_overlay_and_bad_input_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _require_trained_artifacts()
    jpg_path = _make_synthetic_leaf_jpg(tmp_path)
    out_json = tmp_path / "pred.json"
    overlay_dir = tmp_path / "overlays"

    rc = predict_cli.main(
        [
            str(jpg_path),
            "--top-k",
            "3",
            "--json",
            "--output-json",
            str(out_json),
            "--save-overlay-dir",
            str(overlay_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["model"]["artifact_key"] == "primary_hierarchical"
    assert len(parsed["prediction"]["top_k_species"]) == 3
    assert out_json.is_file()
    assert (overlay_dir / parsed["overlay_filename"]).is_file()

    # Non-existent file exits cleanly with rc=1.
    rc_missing = predict_cli.main([str(tmp_path / "does_not_exist.jpg")])
    assert rc_missing == 1

    # Corrupt image bytes exit cleanly with rc=1.
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")
    rc_corrupt = predict_cli.main([str(corrupt)])
    assert rc_corrupt == 1


def test_real_locked_test_image_cli_vs_bytes_zero_diff() -> None:
    _require_trained_artifacts()
    if not (
        SPLIT_MANIFEST_PATH.is_file()
        and (DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt").is_file()
    ):
        pytest.skip("Local Leafsnap images not present.")

    manifest = load_split_manifest(
        SPLIT_MANIFEST_PATH, leafsnap_root=DEFAULT_LEAFSNAP_ROOT, verify_files=False
    )
    sample_row = manifest[manifest["split"] == "test"].iloc[0]
    img_path = Path(str(sample_row["image_abs_path"]))

    engine = LeafInferenceEngine.from_model_card()
    p_path = engine.predict_image(img_path, top_k=3)
    p_bytes = engine.predict_image(img_path.read_bytes(), top_k=3)

    assert float(np.max(np.abs(p_path.feature_vector - p_bytes.feature_vector))) == 0.0
    assert float(np.max(np.abs(p_path.species_proba - p_bytes.species_proba))) == 0.0
    assert p_path.is_valid_leaf_mask is True


def test_streamlit_demo_app_headless_apptest() -> None:
    _require_trained_artifacts()
    from streamlit.testing.v1 import AppTest

    app_path = REPO_ROOT / "app" / "demo_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.title) >= 1

    # Switch routing mode to Hard and re-run to verify live interactive state transition.
    if len(at.sidebar.radio) >= 1:
        at.sidebar.radio[0].set_value("hard")
        at.run()
        assert len(at.exception) == 0
