"""Cryptographically verified model serialization and portable model_card.json I/O.

Security-first guarantees:
  1. Path confinement: all binary ``.joblib`` artifacts are confined strictly inside
     ``models/`` (rejecting ``..``, drive letters, backslashes, or external paths).
  2. Zero-TOCTOU SHA-256 gate: ``load_verified_model()`` reads the ``.joblib`` bytes
     into memory (under a 128 MB cap) and verifies ``hmac.compare_digest(sha256, expected)``
     BEFORE invoking ``joblib.load(io.BytesIO(raw_bytes))``. Any single-byte tampering
     aborts before Python pickle deserialization can run.
  3. Public GitHub portability: ``models/model_card.json`` is validated to contain zero
     host filesystem paths, drive letters, or backslashes.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import platform
import re
from pathlib import Path
from typing import Any

import cv2
import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import skimage
import sklearn
import xgboost

from src.config import MODEL_CARD_PATH, MODELS_DIR, RANDOM_STATE
from src.data.dataset import _resolve_confined_path
from src.features.extractors import EXTRACTOR_VERSION, N_FEATURES
from src.models.estimators import _normalize_proba_rows

MODEL_CARD_SCHEMA_VERSION: str = "1.0.0"
MAX_MODEL_ARTIFACT_BYTES: int = 128 * 1024 * 1024  # 128 MB safety cap
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_RE = re.compile(r"(^|[^A-Za-z0-9])[A-Za-z]:[/\\]")


def compute_bytes_sha256(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def collect_library_versions() -> dict[str, str]:
    """Capture exact runtime library versions for reproducibility audits."""
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scipy": str(scipy.__version__),
        "scikit-learn": str(sklearn.__version__),
        "scikit-image": str(skimage.__version__),
        "opencv": str(cv2.__version__),
        "lightgbm": str(lightgbm.__version__),
        "xgboost": str(xgboost.__version__),
        "joblib": str(joblib.__version__),
    }


def compute_train_oof_confidence_threshold(
    y_true: np.ndarray,
    oof_proba: np.ndarray,
    classes: np.ndarray,
    *,
    target_precision: float = 0.98,
    min_coverage: float = 0.10,
) -> dict[str, float]:
    """Select the low-confidence warning threshold tau* STRICTLY from train OOF probabilities.

    Chooses the lowest threshold ``tau in [0.30, 0.95]`` whose covered subset
    (``max_p >= tau``) achieves empirical accuracy >= ``target_precision`` with at least
    ``min_coverage`` fraction of samples.
    """
    y_t = np.asarray(y_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    proba = _normalize_proba_rows(oof_proba)
    max_p = np.max(proba, axis=1)
    y_pred = cls[np.argmax(proba, axis=1)]
    correct = y_pred == y_t

    n = len(y_t)
    min_count = max(1, int(np.ceil(n * min_coverage)))
    grid = np.round(np.linspace(0.30, 0.95, 131), 4)

    chosen_tau: float | None = None
    best_fallback_tau = 0.80
    best_fallback_acc = -1.0

    for tau in grid.tolist():
        mask = max_p >= tau
        cnt = int(mask.sum())
        if cnt < min_count:
            continue
        acc = float(np.mean(correct[mask]))
        if acc > best_fallback_acc:
            best_fallback_acc = acc
            best_fallback_tau = float(tau)
        if acc >= target_precision:
            chosen_tau = float(tau)
            break

    tau_star = best_fallback_tau if chosen_tau is None else chosen_tau
    hi_mask = max_p >= tau_star
    lo_mask = ~hi_mask
    cov = float(np.mean(hi_mask))
    hi_acc = float(np.mean(correct[hi_mask])) if np.any(hi_mask) else 0.0
    lo_acc = float(np.mean(correct[lo_mask])) if np.any(lo_mask) else 0.0

    return {
        "target_precision": float(target_precision),
        "tau_warn": float(tau_star),
        "train_oof_coverage": cov,
        "train_oof_high_conf_accuracy": hi_acc,
        "train_oof_low_conf_accuracy": lo_acc,
        "train_oof_low_conf_count": int(lo_mask.sum()),
    }


def _assert_no_host_path_leakage(obj: Any, path_label: str = "root") -> None:
    """Recursively verify that no string in model_card.json leaks host paths."""
    if isinstance(obj, str):
        if "\\" in obj or _WIN_DRIVE_RE.search(obj) or "/.." in obj or "../" in obj or obj == "..":
            raise ValueError(
                f"Unsafe or non-portable path string detected in model_card.json at {path_label}: {obj!r}"
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_host_path_leakage(str(k), f"{path_label}.<key>")
            _assert_no_host_path_leakage(v, f"{path_label}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_host_path_leakage(item, f"{path_label}[{idx}]")


def _validate_single_joblib_filename(filename: str) -> str:
    """Validate that an artifact filename is a single safe ``.joblib`` basename."""
    s = str(filename).strip()
    if (
        not s
        or "/" in s
        or "\\" in s
        or ":" in s
        or ".." in s
        or Path(s).name != s
        or not s.endswith(".joblib")
    ):
        raise ValueError(f"Unsafe or invalid joblib artifact filename: {filename!r}")
    return s


def validate_model_card(card: dict[str, Any]) -> None:
    """Enforce schema, SHA-256 digest format, path confinement, and portability rules."""
    required_keys = {
        "schema_version",
        "random_state",
        "extractor_version",
        "feature_count",
        "manifest_rel_path",
        "manifest_sha256",
        "default_artifact_key",
        "genera",
        "classes",
        "species_to_genus",
        "confidence_thresholds",
        "artifacts",
        "library_versions",
    }
    missing = required_keys - set(card.keys())
    if missing:
        raise ValueError(f"model_card.json missing required fields: {sorted(missing)}")

    _assert_no_host_path_leakage(card)

    if not _HEX64_RE.match(str(card["manifest_sha256"])):
        raise ValueError(f"Invalid manifest_sha256 in model_card.json: {card['manifest_sha256']!r}")
    if int(card["feature_count"]) != N_FEATURES:
        raise ValueError(
            f"model_card.json feature_count={card['feature_count']} != N_FEATURES={N_FEATURES}"
        )

    artifacts = card["artifacts"]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("model_card.json 'artifacts' must be a non-empty mapping.")
    if card["default_artifact_key"] not in artifacts:
        raise ValueError(
            f"default_artifact_key {card['default_artifact_key']!r} not found in artifacts."
        )

    for key, entry in artifacts.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Artifact entry {key!r} must be a dict.")
        fname = _validate_single_joblib_filename(str(entry.get("filename", "")))
        expected_rel = f"models/{fname}"
        if entry.get("rel_path") != expected_rel:
            raise ValueError(
                f"Artifact {key!r} rel_path {entry.get('rel_path')!r} != {expected_rel!r}"
            )
        sha = str(entry.get("sha256", ""))
        if not _HEX64_RE.match(sha):
            raise ValueError(f"Artifact {key!r} has invalid SHA-256 digest: {sha!r}")
        size_b = int(entry.get("size_bytes", 0))
        if size_b <= 0 or size_b > MAX_MODEL_ARTIFACT_BYTES:
            raise ValueError(
                f"Artifact {key!r} size_bytes={size_b} outside valid range (0, {MAX_MODEL_ARTIFACT_BYTES}]."
            )


def save_verified_model_bundle(
    artifacts_to_save: dict[str, dict[str, Any]],
    *,
    default_artifact_key: str,
    manifest_sha256: str,
    genera: list[str],
    classes: list[str],
    species_to_genus: dict[str, str],
    confidence_thresholds: dict[str, Any],
    metrics_summary: dict[str, Any],
    models_dir: Path = MODELS_DIR,
    model_card_path: Path = MODEL_CARD_PATH,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Serialize frozen models to ``models/*.joblib`` and write verified ``model_card.json``."""
    out_models_dir = Path(models_dir).resolve()
    out_models_dir.mkdir(parents=True, exist_ok=True)
    card_path = Path(model_card_path)
    card_path.parent.mkdir(parents=True, exist_ok=True)

    if card_path.is_file() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing locked model card at {card_path}. "
            "Pass overwrite=True only when intentionally regenerating."
        )

    artifact_records: dict[str, dict[str, Any]] = {}
    for key, spec in artifacts_to_save.items():
        fname = _validate_single_joblib_filename(str(spec["filename"]))
        target_path = _resolve_confined_path(out_models_dir, fname)
        joblib.dump(spec["model"], target_path, compress=3)
        raw_bytes = target_path.read_bytes()
        if len(raw_bytes) > MAX_MODEL_ARTIFACT_BYTES:
            target_path.unlink(missing_ok=True)
            raise ValueError(
                f"Serialized artifact {fname} exceeds {MAX_MODEL_ARTIFACT_BYTES} bytes."
            )
        artifact_records[key] = {
            "filename": fname,
            "rel_path": f"models/{fname}",
            "sha256": compute_bytes_sha256(raw_bytes),
            "size_bytes": int(len(raw_bytes)),
            "architecture": str(spec["architecture"]),
            "model_family": str(spec["model_family"]),
            "feature_preset": str(spec["feature_preset"]),
            "n_features": int(spec["n_features"]),
            "routing": None if spec.get("routing") is None else str(spec["routing"]),
            "description": str(spec.get("description", "")),
        }

    card: dict[str, Any] = {
        "schema_version": MODEL_CARD_SCHEMA_VERSION,
        "random_state": int(RANDOM_STATE),
        "extractor_version": EXTRACTOR_VERSION,
        "feature_count": int(N_FEATURES),
        "manifest_rel_path": "data/processed/split_manifest.csv",
        "manifest_sha256": str(manifest_sha256),
        "default_artifact_key": str(default_artifact_key),
        "genera": [str(g) for g in genera],
        "classes": [str(c) for c in classes],
        "species_to_genus": {str(k): str(v) for k, v in species_to_genus.items()},
        "confidence_thresholds": confidence_thresholds,
        "artifacts": artifact_records,
        "metrics_summary": metrics_summary,
        "library_versions": collect_library_versions(),
    }

    validate_model_card(card)
    payload = (json.dumps(card, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    card_path.write_bytes(payload)
    return card


def load_model_card(model_card_path: Path = MODEL_CARD_PATH) -> dict[str, Any]:
    """Load and validate ``models/model_card.json``."""
    card_path = Path(model_card_path)
    if not card_path.is_file():
        raise FileNotFoundError(
            f"Model card not found at {card_path}. Run scripts/train_final_and_eval_test.py first."
        )
    card = json.loads(card_path.read_text(encoding="utf-8"))
    validate_model_card(card)
    return card


def load_verified_model(
    artifact_key: str | None = None,
    *,
    model_card_path: Path = MODEL_CARD_PATH,
    models_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 digest on in-memory bytes BEFORE deserializing a ``.joblib`` model.

    Returns ``(model, artifact_entry, model_card)``.
    """
    card_path = Path(model_card_path)
    card = load_model_card(card_path)
    key = card["default_artifact_key"] if artifact_key is None else str(artifact_key)
    if key not in card["artifacts"]:
        raise KeyError(
            f"Artifact key {key!r} not in model_card.json. Available: {sorted(card['artifacts'])}"
        )

    entry = card["artifacts"][key]
    fname = _validate_single_joblib_filename(str(entry["filename"]))
    base_dir = Path(models_dir).resolve() if models_dir is not None else card_path.parent.resolve()
    artifact_path = _resolve_confined_path(base_dir, fname)

    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Local model binary not found at {artifact_path}. "
            "Re-run scripts/train_final_and_eval_test.py to generate local .joblib weights."
        )

    file_size = artifact_path.stat().st_size
    if file_size <= 0 or file_size > MAX_MODEL_ARTIFACT_BYTES:
        raise ValueError(
            f"Model binary size ({file_size} bytes) exceeds safety limit {MAX_MODEL_ARTIFACT_BYTES}."
        )

    # Zero-TOCTOU pattern: read bytes once, verify SHA-256, then deserialize from memory buffer.
    raw_bytes = artifact_path.read_bytes()
    actual_sha = compute_bytes_sha256(raw_bytes)
    expected_sha = str(entry["sha256"])
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise ValueError(
            f"Model artifact SHA-256 integrity check failed for {fname}: "
            f"actual={actual_sha}, expected={expected_sha}. Refusing to deserialize."
        )

    model = joblib.load(io.BytesIO(raw_bytes))
    return model, entry, card
