"""Unit tests for ADR-04 4-metric evaluation, error taxonomy, significance tests, and test quarantine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import RANDOM_STATE  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    apply_holm_bonferroni,
    compare_models_statistically,
    decompose_hierarchical_errors,
    run_paired_cv_experiment,
)
from src.features.extractors import N_FEATURES  # noqa: E402
from src.models import HierarchicalLeafClassifier, build_classical_estimator  # noqa: E402


def _make_synthetic_cv_frame(seed: int = RANDOM_STATE) -> tuple[np.ndarray, pd.DataFrame, list[tuple[int, np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    taxonomy = {
        "Acer": ["Acer palmatum", "Acer rubrum", "Acer saccharum"],
        "Betula": ["Betula lenta", "Betula nigra"],
        "Ulmus": ["Ulmus americana", "Ulmus rubra"],
    }
    rows: list[dict[str, object]] = []
    feats: list[np.ndarray] = []

    leaf_idx = 0
    for g_i, (genus, sp_list) in enumerate(taxonomy.items()):
        for s_i, sp in enumerate(sp_list):
            center = np.zeros(N_FEATURES, dtype=np.float64)
            center[g_i * 10 : g_i * 10 + 10] = 2.0
            center[35 + (g_i * 4 + s_i) * 5 : 35 + (g_i * 4 + s_i) * 5 + 5] = 1.6
            for _ in range(9):  # 9 leaves per species -> 3 leaves per fold in 3-fold CV
                leaf_idx += 1
                lid = f"l{leaf_idx:03d}-01"
                leaf_noise = rng.normal(0.0, 0.7, size=N_FEATURES)
                for shot in range(4):
                    feats.append(center + leaf_noise + rng.normal(0.0, 0.4, size=N_FEATURES))
                    rows.append(
                        {
                            "file_id": len(rows) + 1,
                            "genus": genus,
                            "species": sp,
                            "leaf_id": lid,
                            "shot_num": shot + 1,
                            "split": "train",
                        }
                    )

    X = np.vstack(feats).astype(np.float64)
    df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    splits = [(fid, tr, va) for fid, (tr, va) in enumerate(sgkf.split(df, df["species"], df["leaf_id"]))]
    return X, df, splits


def test_paired_cv_4metric_contract_oracle_bound_and_error_partition() -> None:
    X, df, splits = _make_synthetic_cv_frame()
    flat_est = build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1)
    hier_est = HierarchicalLeafClassifier(
        stage1_estimator=build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1),
        stage2_estimator=build_classical_estimator("logreg", feature_preset="all_features", seed=RANDOM_STATE, n_jobs=1),
        routing="soft",
    )

    res = run_paired_cv_experiment(
        X,
        df,
        splits,
        flat_estimator=flat_est,
        hier_estimator=hier_est,
        experiment_name="unit_test_logreg",
        cv_name="leaf_id_3fold",
        model_family="logreg",
        feature_preset="all_features",
        n_features=N_FEATURES,
    )

    assert len(res.fold_metrics) == 3
    assert res.summary["n_eval_images"] == len(df)
    assert res.stage1_confusion_matrix.shape == (3, 3)
    assert int(res.stage1_confusion_matrix.sum()) == len(df)

    # Mathematical invariant: Oracle Top-1 >= Hard-Routed Top-1 (true genus is strictly better or equal).
    assert res.summary["oracle_oof_top1"] + 1e-12 >= res.summary["hier_hard_oof_top1"]

    # Exact Type-I + Type-II error partition invariant holds for Hard, Soft, and Flat.
    for decomp in (res.error_decomp_hard, res.error_decomp_soft, res.error_decomp_flat):
        assert (
            decomp["n_type1_genus_errors"] + decomp["n_type2_sibling_errors"]
            == decomp["n_total_errors"]
        )

    # Per-genus global-FP-aware species Macro-F1 weighted by n_species must equal overall Macro-F1.
    weighted_soft = float(
        np.sum(res.per_genus_df["hier_soft_macro_f1"] * res.per_genus_df["n_species"])
        / res.per_genus_df["n_species"].sum()
    )
    assert abs(weighted_soft - res.summary["hier_soft_oof_f1"]) < 1e-12


def test_cluster_robust_mcnemar_bootstrap_and_holm_bonferroni() -> None:
    classes = np.array(["Acer rubrum", "Betula nigra", "Tilia cordata"], dtype=object)
    # 60 independent physical leaves x 4 shots = 240 images.
    rng = np.random.default_rng(42)
    y_true_list: list[str] = []
    leaf_list: list[str] = []
    pa_rows: list[np.ndarray] = []
    pb_rows: list[np.ndarray] = []

    for leaf_i in range(60):
        c_idx = leaf_i % 3
        lid = f"leaf_{leaf_i:03d}"
        # Model A gets 54/60 leaves right; Model B gets 30/60 leaves right.
        a_right = leaf_i < 54
        b_right = leaf_i < 30
        for _ in range(4):
            y_true_list.append(str(classes[c_idx]))
            leaf_list.append(lid)
            pa = np.full(3, 0.05, dtype=np.float64)
            pa[c_idx if a_right else (c_idx + 1) % 3] = 0.90
            pb = np.full(3, 0.05, dtype=np.float64)
            pb[c_idx if b_right else (c_idx + 1) % 3] = 0.90
            pa_rows.append(pa)
            pb_rows.append(pb)

    y_true = np.asarray(y_true_list, dtype=object)
    lids = np.asarray(leaf_list, dtype=object)
    pa_mat = np.vstack(pa_rows)
    pb_mat = np.vstack(pb_rows)

    # 1. Identical models -> exact zero delta and p == 1.0.
    same = compare_models_statistically(y_true, pa_mat, pa_mat, classes, lids, n_bootstrap=1000, seed=42)
    assert same["delta_macro_f1"] == 0.0
    assert same["p_mcnemar_img"] == 1.0
    assert same["p_mcnemar_leaf"] == 1.0
    assert same["p_boot_macro_f1"] == 1.0

    # 2. Clearly superior Model A -> significant at both leaf McNemar and cluster bootstrap.
    diff = compare_models_statistically(y_true, pa_mat, pb_mat, classes, lids, n_bootstrap=2000, seed=42)
    expected_f1_a = float(f1_score(y_true, classes[np.argmax(pa_mat, axis=1)], labels=classes, average="macro"))
    expected_f1_b = float(f1_score(y_true, classes[np.argmax(pb_mat, axis=1)], labels=classes, average="macro"))
    assert abs(diff["macro_f1_a"] - expected_f1_a) < 1e-12
    assert abs(diff["macro_f1_b"] - expected_f1_b) < 1e-12
    assert diff["n_leaves"] == 60
    assert diff["leaf_n10"] == 24
    assert diff["leaf_n01"] == 0
    assert diff["p_mcnemar_leaf"] < 1e-5
    assert diff["p_boot_macro_f1"] < 0.005
    assert diff["delta_f1_ci95_low"] > 0.20

    # 3. Holm-Bonferroni adjustment exactness.
    adj = apply_holm_bonferroni([0.04, 0.005, 0.20, 0.01])
    assert np.allclose(adj, [0.08, 0.02, 0.20, 0.03], atol=1e-12)


def test_decompose_errors_tracks_soft_routing_rescue() -> None:
    y_sp = np.array(["Acer rubrum", "Betula nigra", "Ulmus rubra"], dtype=object)
    y_gen = np.array(["Acer", "Betula", "Ulmus"], dtype=object)
    # Sample 1: Stage-1 wrong (predicted Ulmus), yet Soft Routing rescued exact Betula nigra!
    s1_gen = np.array(["Acer", "Ulmus", "Betula"], dtype=object)
    e2e_sp = np.array(["Acer palmatum", "Betula nigra", "Betula lenta"], dtype=object)

    d = decompose_hierarchical_errors(y_sp, y_gen, s1_gen, e2e_sp)
    assert d["n_total_errors"] == 2
    assert d["n_type1_genus_errors"] == 1  # Ulmus rubra -> Betula lenta
    assert d["n_type2_sibling_errors"] == 1  # Acer rubrum -> Acer palmatum
    assert d["n_stage1_genus_errors"] == 2
    assert d["n_soft_rescued"] == 1  # Betula nigra rescued!


def test_locked_test_quarantine_blocks_test_rows_and_forbids_override_in_phase3() -> None:
    X, df, splits = _make_synthetic_cv_frame()
    df_with_test = df.copy()
    df_with_test.loc[0, "split"] = "test"

    est = build_classical_estimator("logreg", feature_preset="shape_only", seed=RANDOM_STATE, n_jobs=1)
    hier = HierarchicalLeafClassifier(est, est, routing="soft")
    with pytest.raises(PermissionError, match="locked test quarantine"):
        run_paired_cv_experiment(
            X,
            df_with_test,
            splits,
            flat_estimator=est,
            hier_estimator=hier,
            experiment_name="blocked",
            cv_name="blocked",
            model_family="logreg",
            feature_preset="shape_only",
            n_features=26,
        )

    # Static anti-leakage audit: library modules and Phase-3 scripts must never access locked test.
    for py_file in (
        REPO_ROOT / "src" / "models" / "estimators.py",
        REPO_ROOT / "src" / "models" / "hierarchical.py",
        REPO_ROOT / "src" / "models" / "artifact_io.py",
        REPO_ROOT / "src" / "evaluation" / "metrics.py",
        REPO_ROOT / "src" / "evaluation" / "error_analysis.py",
        REPO_ROOT / "scripts" / "train_and_eval_cv.py",
    ):
        text = py_file.read_text(encoding="utf-8")
        assert "allow_locked_test=True" not in text
        assert "get_locked_test_df" not in text
