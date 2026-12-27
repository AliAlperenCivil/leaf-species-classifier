"""Security, portability, SHA-256 pre-load gate, and round-trip tests for model artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_CARD_PATH, MODELS_DIR, RANDOM_STATE, SPLIT_MANIFEST_PATH  # noqa: E402
from src.data.splits import compute_manifest_sha256  # noqa: E402
from src.features.extractors import N_FEATURES  # noqa: E402
from src.models import (  # noqa: E402
    HierarchicalLeafClassifier,
    build_classical_estimator,
    compute_bytes_sha256,
    compute_train_oof_confidence_threshold,
    load_model_card,
    load_verified_model,
    save_verified_model_bundle,
    validate_model_card,
)


def _fit_tiny_hierarchical() -> tuple[HierarchicalLeafClassifier, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    species = ["Acer palmatum", "Acer rubrum", "Betula lenta", "Betula nigra"]
    X_list, y_list, g_list = [], [], []
    lid = 0
    for s_i, sp in enumerate(species):
        center = np.zeros(N_FEATURES, dtype=np.float64)
        center[s_i * 10 : s_i * 10 + 10] = 2.0
        for _ in range(4):
            lid += 1
            for _ in range(3):
                X_list.append(center + rng.normal(0.0, 0.3, size=N_FEATURES))
                y_list.append(sp)
                g_list.append(f"leaf_{lid}")
    X = np.vstack(X_list).astype(np.float64)
    y = np.asarray(y_list, dtype=object)
    groups = np.asarray(g_list, dtype=object)
    s1 = build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1)
    s2 = build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1)
    model = HierarchicalLeafClassifier(s1, s2, routing="soft").fit(X, y, groups=groups)
    return model, X


def test_save_and_load_verified_model_exact_parity_and_overwrite_guard(tmp_path: Path) -> None:
    model, X = _fit_tiny_hierarchical()
    fake_sha = "a" * 64
    card_path = tmp_path / "models" / "model_card.json"
    models_dir = tmp_path / "models"

    card = save_verified_model_bundle(
        {
            "primary_hierarchical": {
                "model": model,
                "filename": "hierarchical_champion.joblib",
                "architecture": "two_stage_hierarchical",
                "model_family": "logreg",
                "feature_preset": "all_features",
                "n_features": N_FEATURES,
                "routing": "soft",
                "description": "Synthetic parity model",
            }
        },
        default_artifact_key="primary_hierarchical",
        manifest_sha256=fake_sha,
        genera=model.genera_.tolist(),
        classes=model.classes_.tolist(),
        species_to_genus=model.species_to_genus_,
        confidence_thresholds={"tau_warn": 0.75},
        metrics_summary={"unit_test": True},
        models_dir=models_dir,
        model_card_path=card_path,
        overwrite=False,
    )

    assert card["artifacts"]["primary_hierarchical"]["rel_path"] == "models/hierarchical_champion.joblib"
    loaded_model, entry, loaded_card = load_verified_model(
        "primary_hierarchical", model_card_path=card_path, models_dir=models_dir
    )
    assert entry["sha256"] == card["artifacts"]["primary_hierarchical"]["sha256"]
    assert loaded_card["manifest_sha256"] == fake_sha
    assert float(np.max(np.abs(model.predict_proba(X) - loaded_model.predict_proba(X)))) == 0.0

    # Overwrite guard blocks silent regeneration when overwrite=False.
    with pytest.raises(FileExistsError):
        save_verified_model_bundle(
            {
                "primary_hierarchical": {
                    "model": model,
                    "filename": "hierarchical_champion.joblib",
                    "architecture": "two_stage_hierarchical",
                    "model_family": "logreg",
                    "feature_preset": "all_features",
                    "n_features": N_FEATURES,
                    "routing": "soft",
                }
            },
            default_artifact_key="primary_hierarchical",
            manifest_sha256=fake_sha,
            genera=model.genera_.tolist(),
            classes=model.classes_.tolist(),
            species_to_genus=model.species_to_genus_,
            confidence_thresholds={"tau_warn": 0.75},
            metrics_summary={},
            models_dir=models_dir,
            model_card_path=card_path,
            overwrite=False,
        )


def test_tampered_joblib_aborts_before_pickle_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _ = _fit_tiny_hierarchical()
    models_dir = tmp_path / "models"
    card_path = models_dir / "model_card.json"

    save_verified_model_bundle(
        {
            "primary_hierarchical": {
                "model": model,
                "filename": "hierarchical_champion.joblib",
                "architecture": "two_stage_hierarchical",
                "model_family": "logreg",
                "feature_preset": "all_features",
                "n_features": N_FEATURES,
                "routing": "soft",
            }
        },
        default_artifact_key="primary_hierarchical",
        manifest_sha256="b" * 64,
        genera=model.genera_.tolist(),
        classes=model.classes_.tolist(),
        species_to_genus=model.species_to_genus_,
        confidence_thresholds={"tau_warn": 0.75},
        metrics_summary={},
        models_dir=models_dir,
        model_card_path=card_path,
        overwrite=True,
    )

    # Flip 1 byte in the serialized joblib artifact.
    artifact_file = models_dir / "hierarchical_champion.joblib"
    raw = bytearray(artifact_file.read_bytes())
    raw[-1] ^= 0xFF
    artifact_file.write_bytes(bytes(raw))

    # Prove joblib.load is NEVER invoked when SHA-256 verification fails.
    def _forbid_deserialization(*args: object, **kwargs: object) -> None:
        raise AssertionError("SECURITY FAILURE: joblib.load was called on a tampered file!")

    monkeypatch.setattr(joblib, "load", _forbid_deserialization)

    with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
        load_verified_model("primary_hierarchical", model_card_path=card_path, models_dir=models_dir)


def test_model_card_rejects_path_traversal_and_host_path_leakage(tmp_path: Path) -> None:
    model, _ = _fit_tiny_hierarchical()
    models_dir = tmp_path / "models"
    card_path = models_dir / "model_card.json"

    card = save_verified_model_bundle(
        {
            "primary_hierarchical": {
                "model": model,
                "filename": "hierarchical_champion.joblib",
                "architecture": "two_stage_hierarchical",
                "model_family": "logreg",
                "feature_preset": "all_features",
                "n_features": N_FEATURES,
                "routing": "soft",
            }
        },
        default_artifact_key="primary_hierarchical",
        manifest_sha256="c" * 64,
        genera=model.genera_.tolist(),
        classes=model.classes_.tolist(),
        species_to_genus=model.species_to_genus_,
        confidence_thresholds={"tau_warn": 0.75},
        metrics_summary={},
        models_dir=models_dir,
        model_card_path=card_path,
        overwrite=True,
    )

    # Tamper 1: path traversal filename.
    bad_trav = json.loads(json.dumps(card))
    bad_trav["artifacts"]["primary_hierarchical"]["filename"] = "../evil.joblib"
    bad_trav["artifacts"]["primary_hierarchical"]["rel_path"] = "models/../evil.joblib"
    with pytest.raises(ValueError):
        validate_model_card(bad_trav)

    # Tamper 2: leaked Windows host path inside description metadata.
    bad_host = json.loads(json.dumps(card))
    bad_host["artifacts"]["primary_hierarchical"]["description"] = r"Trained at C:\Users\secret\repo"
    with pytest.raises(ValueError, match="non-portable path"):
        validate_model_card(bad_host)


def test_train_oof_confidence_threshold_selects_high_precision_operating_point() -> None:
    classes = np.array(["A", "B", "C"], dtype=object)
    # 80 high-confidence correct predictions (p=0.92), 20 low-confidence wrong predictions (p=0.45).
    y_true = np.array(["A"] * 100, dtype=object)
    proba = np.zeros((100, 3), dtype=np.float64)
    proba[:80] = [0.92, 0.04, 0.04]
    proba[80:] = [0.30, 0.45, 0.25]

    res = compute_train_oof_confidence_threshold(y_true, proba, classes, target_precision=0.98)
    assert res["tau_warn"] > 0.45
    assert res["tau_warn"] <= 0.92
    assert res["train_oof_high_conf_accuracy"] == 1.0
    assert abs(res["train_oof_coverage"] - 0.80) < 1e-9
    assert res["train_oof_low_conf_count"] == 20


def test_repo_model_card_portability_and_local_sha256_consistency() -> None:
    if not MODEL_CARD_PATH.is_file():
        pytest.skip("models/model_card.json not yet generated.")

    card = load_model_card(MODEL_CARD_PATH)
    if SPLIT_MANIFEST_PATH.is_file():
        assert card["manifest_sha256"] == compute_manifest_sha256(SPLIT_MANIFEST_PATH)

    # Confirm zero raw backslashes or drive paths in tracked JSON text.
    raw_text = MODEL_CARD_PATH.read_text(encoding="utf-8")
    assert "\\\\" not in raw_text
    assert "C:/" not in raw_text

    # If local gitignored .joblib binaries exist, confirm every SHA-256 matches model_card.json.
    for key, entry in card["artifacts"].items():
        fpath = MODELS_DIR / entry["filename"]
        if fpath.is_file():
            assert compute_bytes_sha256(fpath.read_bytes()) == entry["sha256"]
