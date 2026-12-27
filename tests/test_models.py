"""Unit tests for classical ML estimators, FeatureSubsetSelector, and HierarchicalLeafClassifier."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import RANDOM_STATE  # noqa: E402
from src.features.extractors import N_FEATURES, select_feature_indices  # noqa: E402
from src.models import (  # noqa: E402
    CORE_MODEL_FAMILIES,
    HierarchicalLeafClassifier,
    build_classical_estimator,
    fit_with_optional_groups,
    infer_genus_from_species,
)


def _make_synthetic_leaf_dataset(
    seed: int = RANDOM_STATE,
    exclude_species: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate separable 112-dim synthetic multi-genus leaf features with 4 shots per leaf."""
    rng = np.random.default_rng(seed)
    taxonomy = {
        "Acer": ["Acer palmatum", "Acer rubrum", "Acer ginnala"],
        "Betula": ["Betula lenta", "Betula nigra"],
        "Tilia": ["Tilia americana", "Tilia cordata"],
    }
    genus_centers = {
        "Acer": np.linspace(1.5, 2.5, N_FEATURES),
        "Betula": np.linspace(-2.5, -1.5, N_FEATURES),
        "Tilia": np.linspace(-0.3, 0.3, N_FEATURES),
    }

    X_rows: list[np.ndarray] = []
    y_sp: list[str] = []
    y_gen: list[str] = []
    leaf_ids: list[str] = []

    leaf_counter = 0
    for genus, sp_list in taxonomy.items():
        g_center = genus_centers[genus]
        for sp_idx, sp in enumerate(sp_list):
            if exclude_species is not None and sp == exclude_species:
                continue
            sp_shift = np.zeros(N_FEATURES, dtype=np.float64)
            sp_shift[(sp_idx * 17) % N_FEATURES : ((sp_idx * 17) % N_FEATURES) + 12] = 1.8
            for _ in range(6):  # 6 physical leaves per species
                leaf_counter += 1
                lid = f"syn{leaf_counter:03d}-01"
                leaf_offset = rng.normal(0.0, 0.35, size=N_FEATURES)
                for _ in range(4):  # 4 shots per physical leaf
                    shot = g_center + sp_shift + leaf_offset + rng.normal(0.0, 0.2, size=N_FEATURES)
                    X_rows.append(shot)
                    y_sp.append(sp)
                    y_gen.append(genus)
                    leaf_ids.append(lid)

    return (
        np.vstack(X_rows).astype(np.float64),
        np.asarray(y_sp, dtype=object),
        np.asarray(y_gen, dtype=object),
        np.asarray(leaf_ids, dtype=object),
    )


def test_all_core_classical_families_zero_warnings_and_probability_contract() -> None:
    X, y_sp, _, leaf_ids = _make_synthetic_leaf_dataset()
    for family in CORE_MODEL_FAMILIES:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            est1 = build_classical_estimator(
                family, feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1
            )
            fit_with_optional_groups(est1, X, y_sp, groups=leaf_ids)
            proba1 = est1.predict_proba(X[:15])

            est2 = build_classical_estimator(
                family, feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1
            )
            fit_with_optional_groups(est2, X, y_sp, groups=leaf_ids)
            proba2 = est2.predict_proba(X[:15])

        assert proba1.shape == (15, len(np.unique(y_sp)))
        assert np.all(np.isfinite(proba1))
        assert np.all(proba1 >= 0.0)
        assert np.allclose(proba1.sum(axis=1), 1.0, atol=1e-9)
        assert float(np.max(np.abs(proba1 - proba2))) < 1e-12


def test_feature_subset_selector_strict_column_isolation() -> None:
    X, y_sp, _, leaf_ids = _make_synthetic_leaf_dataset()
    est = build_classical_estimator("logreg", feature_preset="shape_only", seed=RANDOM_STATE, n_jobs=1)
    fit_with_optional_groups(est, X, y_sp, groups=leaf_ids)

    p_orig = est.predict_proba(X[:20])

    # Corrupt EVERY column outside shape_only (cols 26..111) with extreme values.
    shape_idx = set(select_feature_indices("shape_only").tolist())
    non_shape_idx = [i for i in range(N_FEATURES) if i not in shape_idx]
    X_corrupt = X[:20].copy()
    rng = np.random.default_rng(999)
    X_corrupt[:, non_shape_idx] = rng.uniform(-1e6, 1e6, size=(20, len(non_shape_idx)))

    p_corrupt = est.predict_proba(X_corrupt)
    assert float(np.max(np.abs(p_orig - p_corrupt))) == 0.0


def test_hierarchical_soft_hard_oracle_contracts_and_joblib_parity(tmp_path: Path) -> None:
    X, y_sp, y_gen, leaf_ids = _make_synthetic_leaf_dataset()
    stage1 = build_classical_estimator("svm_rbf", feature_preset="shape_margin_texture", seed=RANDOM_STATE, n_jobs=1)
    stage2 = build_classical_estimator("logreg", feature_preset="shape_margin_texture", seed=RANDOM_STATE, n_jobs=1)

    model = HierarchicalLeafClassifier(stage1_estimator=stage1, stage2_estimator=stage2, routing="soft")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X, y_sp, y_genus=y_gen, groups=leaf_ids)

    # Soft routing: valid probability simplex across all species.
    p_soft = model.predict_proba(X, routing="soft")
    assert p_soft.shape == (len(X), len(model.classes_))
    assert np.allclose(p_soft.sum(axis=1), 1.0, atol=1e-9)

    # Hard routing: strictly zero probability outside the predicted Stage-1 genus.
    p_hard = model.predict_proba(X, routing="hard")
    gen_pred = model.predict_genus(X)
    assert np.allclose(p_hard.sum(axis=1), 1.0, atol=1e-9)
    for row_i, g_hat in enumerate(gen_pred.tolist()):
        allowed = set(model.genus_to_species_indices_[str(g_hat)].tolist())
        outside = [j for j in range(len(model.classes_)) if j not in allowed]
        assert np.all(p_hard[row_i, outside] == 0.0)

    # Oracle routing: strictly zero outside the ground-truth genus.
    p_oracle = model.predict_oracle_species_proba(X, y_gen)
    assert np.allclose(p_oracle.sum(axis=1), 1.0, atol=1e-9)
    for row_i, g_true in enumerate(y_gen.tolist()):
        allowed = set(model.genus_to_species_indices_[str(g_true)].tolist())
        outside = [j for j in range(len(model.classes_)) if j not in allowed]
        assert np.all(p_oracle[row_i, outside] == 0.0)

    # Structured hierarchy output + joblib round-trip parity.
    pred_bundle = model.predict_hierarchy(X[:10], routing="soft")
    assert np.array_equal(pred_bundle.genus_pred, gen_pred[:10])
    assert np.array_equal(pred_bundle.species_pred, model.predict(X[:10], routing="soft"))
    assert len(pred_bundle.stage2_predicted_genus_proba) == 10
    assert all(
        abs(sum(d.values()) - 1.0) < 1e-9 for d in pred_bundle.stage2_predicted_genus_proba
    )

    artifact_path = tmp_path / "hier_model.joblib"
    joblib.dump(model, artifact_path)
    reloaded: HierarchicalLeafClassifier = joblib.load(artifact_path)
    assert float(np.max(np.abs(p_soft - reloaded.predict_proba(X, routing="soft")))) == 0.0
    assert float(np.max(np.abs(p_hard - reloaded.predict_proba(X, routing="hard")))) == 0.0


def test_nested_tuned_heterogeneous_stage2_and_dynamic_species_subset() -> None:
    # Exclude Acer ginnala to mirror 32-species Cross-Tree CV dynamically.
    X, y_sp, _, leaf_ids = _make_synthetic_leaf_dataset(exclude_species="Acer ginnala")
    assert "Acer ginnala" not in set(y_sp.tolist())

    stage1 = build_classical_estimator("logreg_tuned", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1)
    stage2_dict = {
        "Acer": build_classical_estimator("svm_rbf_tuned", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1),
        "Betula": build_classical_estimator("lda", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1),
        "Tilia": build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1),
    }

    model = HierarchicalLeafClassifier(
        stage1_estimator=stage1,
        stage2_estimator=stage2_dict,
        routing="soft",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Omit y_genus explicitly to verify deterministic infer_genus_from_species.
        model.fit(X, y_sp, groups=leaf_ids)

    assert len(model.classes_) == 6
    assert np.array_equal(infer_genus_from_species(model.classes_), np.array(["Acer", "Acer", "Betula", "Betula", "Tilia", "Tilia"], dtype=object))
    proba = model.predict_proba(X[:8])
    assert proba.shape == (8, 6)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-9)
