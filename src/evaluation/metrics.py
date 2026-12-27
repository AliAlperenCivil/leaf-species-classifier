"""ADR-04 4-metric evaluation contract, error taxonomy, and cluster-robust significance tests.

Implements:
  - Unified paired CV runner evaluating (1) Stage-1 Genus, (2) Stage-2 Oracle Species,
    (3) End-to-End Hierarchical Species (Hard & Soft routing), and (4) Flat Baseline
    strictly on identical ``train`` folds with locked-test quarantine checks.
  - Type-I (cross-genus routing) vs. Type-II (intra-genus sibling) error decomposition.
  - Image-level exact McNemar + specimen (``leaf_id``)-level exact McNemar + vectorized
    ``leaf_id`` cluster-bootstrap 95% CI on Macro-F1/Top-1 + Holm-Bonferroni correction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from src.config import RANDOM_STATE
from src.models.estimators import (
    _normalize_proba_rows,
    align_proba_columns,
    fit_with_optional_groups,
)
from src.models.hierarchical import HierarchicalLeafClassifier, infer_genus_from_species


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float]:
    """Compute Macro-F1, Weighted-F1, Top-1, Top-3, and Log-Loss on aligned probabilities."""
    y_t = np.asarray(y_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    proba = _normalize_proba_rows(y_proba)
    if proba.shape != (len(y_t), len(cls)):
        raise ValueError(
            f"Probability shape {proba.shape} does not match (N={len(y_t)}, K={len(cls)})."
        )

    y_pred = cls[np.argmax(proba, axis=1)]
    macro_f1 = float(f1_score(y_t, y_pred, labels=cls, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_pred, labels=cls, average="weighted", zero_division=0))
    top1 = float(accuracy_score(y_t, y_pred))

    if len(cls) <= 3:
        top3 = 1.0
    else:
        top3 = float(top_k_accuracy_score(y_t, proba, k=3, labels=cls))

    clipped = np.clip(proba, 1e-15, 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    nll = float(log_loss(y_t, clipped, labels=cls))

    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "top1_acc": top1,
        "top3_acc": top3,
        "log_loss": nll,
    }


def decompose_hierarchical_errors(
    y_species_true: np.ndarray,
    y_genus_true: np.ndarray,
    stage1_genus_pred: np.ndarray,
    e2e_species_pred: np.ndarray,
    genera: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decompose species errors into exact mutually exclusive Type-I & Type-II errors.

    - Type-I (Cross-Genus Error): final predicted species belongs to the wrong genus.
    - Type-II (Intra-Genus Sibling Error): final predicted species is in the right genus
      but confuses a sibling species within that genus.
    Invariant: ``n_type1_genus_errors + n_type2_sibling_errors == n_total_errors``.
    Also tracks ``n_stage1_genus_errors`` and ``n_soft_rescued`` (samples where Stage-1
    argmax genus was wrong yet soft probabilistic routing recovered the exact species).
    """
    y_sp = np.asarray(y_species_true, dtype=object)
    y_gen = np.asarray(y_genus_true, dtype=object)
    s1_gen = np.asarray(stage1_genus_pred, dtype=object)
    e2e_sp = np.asarray(e2e_species_pred, dtype=object)
    e2e_gen = infer_genus_from_species(e2e_sp)

    n = int(len(y_sp))
    is_err = e2e_sp != y_sp
    is_type1 = is_err & (e2e_gen != y_gen)
    is_type2 = is_err & (e2e_gen == y_gen)
    is_s1_err = s1_gen != y_gen
    is_soft_rescued = is_s1_err & (~is_err)
    is_soft_hurt = (~is_s1_err) & is_type1

    n_err = int(is_err.sum())
    n_t1 = int(is_type1.sum())
    n_t2 = int(is_type2.sum())
    if n_t1 + n_t2 != n_err:
        raise AssertionError("Type-I + Type-II error partition invariant violated.")

    gen_list = (
        np.sort(np.unique(y_gen)).tolist()
        if genera is None
        else [str(g) for g in np.asarray(genera).tolist()]
    )
    per_genus: dict[str, dict[str, Any]] = {}
    for g in gen_list:
        m = y_gen == g
        gn = int(m.sum())
        ge = int((is_err & m).sum())
        gt1 = int((is_type1 & m).sum())
        gt2 = int((is_type2 & m).sum())
        per_genus[str(g)] = {
            "n_samples": gn,
            "n_total_errors": ge,
            "n_type1_genus_errors": gt1,
            "n_type2_sibling_errors": gt2,
            "type1_share_of_errors": float(gt1 / ge) if ge > 0 else 0.0,
            "type2_share_of_errors": float(gt2 / ge) if ge > 0 else 0.0,
            "error_rate": float(ge / gn) if gn > 0 else 0.0,
        }

    return {
        "n_samples": n,
        "n_total_errors": n_err,
        "n_type1_genus_errors": n_t1,
        "n_type2_sibling_errors": n_t2,
        "type1_share_of_errors": float(n_t1 / n_err) if n_err > 0 else 0.0,
        "type2_share_of_errors": float(n_t2 / n_err) if n_err > 0 else 0.0,
        "n_stage1_genus_errors": int(is_s1_err.sum()),
        "n_soft_rescued": int(is_soft_rescued.sum()),
        "n_soft_override_hurt": int(is_soft_hurt.sum()),
        "per_genus": per_genus,
    }


def summarize_per_genus_specialists(
    y_species_true: np.ndarray,
    y_genus_true: np.ndarray,
    classes: np.ndarray,
    genera: np.ndarray,
    stage1_genus_proba: np.ndarray,
    oracle_species_proba: np.ndarray,
    hier_hard_proba: np.ndarray,
    hier_soft_proba: np.ndarray,
    flat_proba: np.ndarray,
) -> pd.DataFrame:
    """Build per-genus breakdown of Stage-1, Oracle Stage-2, End-to-End, and Flat metrics."""
    y_sp = np.asarray(y_species_true, dtype=object)
    y_gen = np.asarray(y_genus_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    gens = np.asarray(genera, dtype=object)

    s1_pred = gens[np.argmax(stage1_genus_proba, axis=1)]
    oracle_pred = cls[np.argmax(oracle_species_proba, axis=1)]
    hard_pred = cls[np.argmax(hier_hard_proba, axis=1)]
    soft_pred = cls[np.argmax(hier_soft_proba, axis=1)]
    flat_pred = cls[np.argmax(flat_proba, axis=1)]

    prec, rec, f1_gen, _ = precision_recall_fscore_support(
        y_gen, s1_pred, labels=gens, average=None, zero_division=0
    )
    decomp_soft = decompose_hierarchical_errors(y_sp, y_gen, s1_pred, soft_pred, genera=gens)
    decomp_hard = decompose_hierarchical_errors(y_sp, y_gen, s1_pred, hard_pred, genera=gens)

    rows: list[dict[str, Any]] = []
    for g_idx, g in enumerate(gens.tolist()):
        g_s = str(g)
        mask_g = y_gen == g_s
        sp_g = np.asarray([s for s in cls.tolist() if str(s).startswith(g_s + " ")], dtype=object)

        # Global-FP-aware per-genus species Macro-F1 (weighted average equals overall Macro-F1).
        oracle_f1 = float(f1_score(y_sp, oracle_pred, labels=sp_g, average="macro", zero_division=0))
        hard_f1 = float(f1_score(y_sp, hard_pred, labels=sp_g, average="macro", zero_division=0))
        soft_f1 = float(f1_score(y_sp, soft_pred, labels=sp_g, average="macro", zero_division=0))
        flat_f1 = float(f1_score(y_sp, flat_pred, labels=sp_g, average="macro", zero_division=0))

        # Identify most confused species pair within this genus under soft routing.
        err_mask = mask_g & (soft_pred != y_sp)
        top_confusion = "none"
        if np.any(err_mask):
            pairs = pd.Series(
                [f"{t} -> {p}" for t, p in zip(y_sp[err_mask].tolist(), soft_pred[err_mask].tolist())]
            ).value_counts()
            top_confusion = f"{pairs.index[0]} ({int(pairs.iloc[0])})"

        ds = decomp_soft["per_genus"][g_s]
        dh = decomp_hard["per_genus"][g_s]
        rows.append(
            {
                "genus": g_s,
                "n_species": int(len(sp_g)),
                "n_samples": int(mask_g.sum()),
                "stage1_precision": float(prec[g_idx]),
                "stage1_recall": float(rec[g_idx]),
                "stage1_f1": float(f1_gen[g_idx]),
                "oracle_species_macro_f1": oracle_f1,
                "oracle_species_top1": float(accuracy_score(y_sp[mask_g], oracle_pred[mask_g])),
                "hier_hard_macro_f1": hard_f1,
                "hier_soft_macro_f1": soft_f1,
                "flat_macro_f1": flat_f1,
                "delta_soft_minus_flat_f1": float(soft_f1 - flat_f1),
                "oracle_minus_soft_gap": float(oracle_f1 - soft_f1),
                "hard_type1_genus_err": int(dh["n_type1_genus_errors"]),
                "hard_type2_sibling_err": int(dh["n_type2_sibling_errors"]),
                "soft_type1_genus_err": int(ds["n_type1_genus_errors"]),
                "soft_type2_sibling_err": int(ds["n_type2_sibling_errors"]),
                "top_soft_confusion": top_confusion,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class PairedCVResult:
    """Complete ADR-04 4-metric CV result for a paired Flat vs. Hierarchical run."""

    experiment_name: str
    cv_name: str
    model_family: str
    feature_preset: str
    n_features: int
    eval_pos: np.ndarray
    classes: np.ndarray
    genera: np.ndarray
    fold_metrics: pd.DataFrame
    summary: dict[str, Any]
    oof_stage1_proba: np.ndarray
    oof_oracle_proba: np.ndarray
    oof_hier_hard_proba: np.ndarray
    oof_hier_soft_proba: np.ndarray
    oof_flat_proba: np.ndarray
    stage1_confusion_matrix: np.ndarray
    error_decomp_hard: dict[str, Any]
    error_decomp_soft: dict[str, Any]
    error_decomp_flat: dict[str, Any]
    per_genus_df: pd.DataFrame


def run_paired_cv_experiment(
    X_train: np.ndarray,
    train_df: pd.DataFrame,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    flat_estimator: BaseEstimator,
    hier_estimator: HierarchicalLeafClassifier,
    *,
    experiment_name: str,
    cv_name: str,
    model_family: str,
    feature_preset: str,
    n_features: int,
    inner_group_col: str = "leaf_id",
) -> PairedCVResult:
    """Evaluate Flat Baseline and 2-Stage Hierarchical model on identical locked train folds.

    Raises ``PermissionError`` immediately if any non-train (locked test) row is passed.
    """
    if "split" in train_df.columns and (train_df["split"] != "train").any():
        raise PermissionError(
            "run_paired_cv_experiment refused non-train rows (locked test quarantine violation!)."
        )
    if len(X_train) != len(train_df):
        raise ValueError(f"X_train length ({len(X_train)}) != train_df length ({len(train_df)}).")

    all_va = np.concatenate([va for _, _, va in splits])
    if len(np.unique(all_va)) != len(all_va):
        raise ValueError("Validation folds overlap: out-of-fold indices must be disjoint.")
    eval_pos = np.sort(all_va)
    pos_to_eval_idx = {int(pos): i for i, pos in enumerate(eval_pos.tolist())}

    y_species_all = train_df["species"].to_numpy(dtype=object)
    y_genus_all = train_df["genus"].to_numpy(dtype=object)
    groups_all = (
        train_df[inner_group_col].to_numpy(dtype=object)
        if inner_group_col in train_df.columns
        else None
    )

    classes = np.sort(np.unique(y_species_all[eval_pos]))
    genera = np.sort(np.unique(y_genus_all[eval_pos]))
    n_eval = int(len(eval_pos))
    n_cls = int(len(classes))
    n_gen = int(len(genera))

    oof_stage1 = np.zeros((n_eval, n_gen), dtype=np.float64)
    oof_oracle = np.zeros((n_eval, n_cls), dtype=np.float64)
    oof_hard = np.zeros((n_eval, n_cls), dtype=np.float64)
    oof_soft = np.zeros((n_eval, n_cls), dtype=np.float64)
    oof_flat = np.zeros((n_eval, n_cls), dtype=np.float64)

    fold_rows: list[dict[str, Any]] = []
    for fold_id, tr_pos, va_pos in splits:
        X_tr, X_va = X_train[tr_pos], X_train[va_pos]
        y_sp_tr, y_sp_va = y_species_all[tr_pos], y_species_all[va_pos]
        y_gen_tr, y_gen_va = y_genus_all[tr_pos], y_genus_all[va_pos]
        g_tr = None if groups_all is None else groups_all[tr_pos]

        # 1. Fit & score Flat Multi-Class Baseline on exact fold tr_pos.
        t0 = time.perf_counter()
        flat_fold = clone(flat_estimator)
        fit_with_optional_groups(flat_fold, X_tr, y_sp_tr, groups=g_tr)
        fit_flat_s = time.perf_counter() - t0
        p_flat = align_proba_columns(
            flat_fold.predict_proba(X_va),
            np.asarray(flat_fold.classes_, dtype=object),
            classes,
        )

        # 2. Fit & score 2-Stage Hierarchical Classifier once on exact same tr_pos.
        t1 = time.perf_counter()
        hier_fold = clone(hier_estimator)
        hier_fold.fit(X_tr, y_sp_tr, y_genus=y_gen_tr, groups=g_tr)
        fit_hier_s = time.perf_counter() - t1

        p_stage1 = align_proba_columns(
            hier_fold.predict_genus_proba(X_va), hier_fold.genera_, genera
        )
        p_oracle = align_proba_columns(
            hier_fold.predict_oracle_species_proba(X_va, y_gen_va),
            hier_fold.classes_,
            classes,
        )
        p_hard = align_proba_columns(
            hier_fold.predict_proba(X_va, routing="hard"), hier_fold.classes_, classes
        )
        p_soft = align_proba_columns(
            hier_fold.predict_proba(X_va, routing="soft"), hier_fold.classes_, classes
        )

        # Store OOF slices cleanly indexed into eval_pos.
        eval_rows = np.asarray([pos_to_eval_idx[int(p)] for p in va_pos.tolist()], dtype=np.int64)
        oof_stage1[eval_rows] = p_stage1
        oof_oracle[eval_rows] = p_oracle
        oof_hard[eval_rows] = p_hard
        oof_soft[eval_rows] = p_soft
        oof_flat[eval_rows] = p_flat

        m_s1 = compute_classification_metrics(y_gen_va, p_stage1, genera)
        m_or = compute_classification_metrics(y_sp_va, p_oracle, classes)
        m_hd = compute_classification_metrics(y_sp_va, p_hard, classes)
        m_sf = compute_classification_metrics(y_sp_va, p_soft, classes)
        m_fl = compute_classification_metrics(y_sp_va, p_flat, classes)

        fold_rows.append(
            {
                "fold_id": int(fold_id),
                "n_train": int(len(tr_pos)),
                "n_val": int(len(va_pos)),
                "stage1_genus_macro_f1": m_s1["macro_f1"],
                "stage1_genus_acc": m_s1["top1_acc"],
                "oracle_species_macro_f1": m_or["macro_f1"],
                "oracle_species_top1": m_or["top1_acc"],
                "oracle_species_top3": m_or["top3_acc"],
                "hier_hard_macro_f1": m_hd["macro_f1"],
                "hier_hard_top1": m_hd["top1_acc"],
                "hier_hard_top3": m_hd["top3_acc"],
                "hier_soft_macro_f1": m_sf["macro_f1"],
                "hier_soft_top1": m_sf["top1_acc"],
                "hier_soft_top3": m_sf["top3_acc"],
                "hier_soft_log_loss": m_sf["log_loss"],
                "flat_macro_f1": m_fl["macro_f1"],
                "flat_top1": m_fl["top1_acc"],
                "flat_top3": m_fl["top3_acc"],
                "flat_log_loss": m_fl["log_loss"],
                "fit_time_flat_s": float(fit_flat_s),
                "fit_time_hier_s": float(fit_hier_s),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    y_sp_eval = y_species_all[eval_pos]
    y_gen_eval = y_genus_all[eval_pos]

    oof_m_s1 = compute_classification_metrics(y_gen_eval, oof_stage1, genera)
    oof_m_or = compute_classification_metrics(y_sp_eval, oof_oracle, classes)
    oof_m_hd = compute_classification_metrics(y_sp_eval, oof_hard, classes)
    oof_m_sf = compute_classification_metrics(y_sp_eval, oof_soft, classes)
    oof_m_fl = compute_classification_metrics(y_sp_eval, oof_flat, classes)

    s1_pred_oof = genera[np.argmax(oof_stage1, axis=1)]
    hard_pred_oof = classes[np.argmax(oof_hard, axis=1)]
    soft_pred_oof = classes[np.argmax(oof_soft, axis=1)]
    flat_pred_oof = classes[np.argmax(oof_flat, axis=1)]

    cm_stage1 = confusion_matrix(y_gen_eval, s1_pred_oof, labels=genera)
    err_hard = decompose_hierarchical_errors(y_sp_eval, y_gen_eval, s1_pred_oof, hard_pred_oof, genera)
    err_soft = decompose_hierarchical_errors(y_sp_eval, y_gen_eval, s1_pred_oof, soft_pred_oof, genera)
    err_flat = decompose_hierarchical_errors(y_sp_eval, y_gen_eval, s1_pred_oof, flat_pred_oof, genera)
    per_genus_df = summarize_per_genus_specialists(
        y_sp_eval,
        y_gen_eval,
        classes,
        genera,
        oof_stage1,
        oof_oracle,
        oof_hard,
        oof_soft,
        oof_flat,
    )

    summary: dict[str, Any] = {
        "experiment": experiment_name,
        "cv_grouping": cv_name,
        "model_family": model_family,
        "feature_preset": feature_preset,
        "n_features": int(n_features),
        "n_eval_images": n_eval,
        "n_species": n_cls,
        # 1. Stage-1 Genus
        "stage1_genus_f1_mean": float(fold_df["stage1_genus_macro_f1"].mean()),
        "stage1_genus_f1_std": float(fold_df["stage1_genus_macro_f1"].std(ddof=0)),
        "stage1_genus_acc_mean": float(fold_df["stage1_genus_acc"].mean()),
        "stage1_genus_oof_f1": oof_m_s1["macro_f1"],
        "stage1_genus_oof_acc": oof_m_s1["top1_acc"],
        # 2. Stage-2 Oracle Species
        "oracle_f1_mean": float(fold_df["oracle_species_macro_f1"].mean()),
        "oracle_f1_std": float(fold_df["oracle_species_macro_f1"].std(ddof=0)),
        "oracle_top1_mean": float(fold_df["oracle_species_top1"].mean()),
        "oracle_oof_f1": oof_m_or["macro_f1"],
        "oracle_oof_top1": oof_m_or["top1_acc"],
        # 3a. End-to-End Hierarchical Hard Routing
        "hier_hard_f1_mean": float(fold_df["hier_hard_macro_f1"].mean()),
        "hier_hard_f1_std": float(fold_df["hier_hard_macro_f1"].std(ddof=0)),
        "hier_hard_top1_mean": float(fold_df["hier_hard_top1"].mean()),
        "hier_hard_top3_mean": float(fold_df["hier_hard_top3"].mean()),
        "hier_hard_oof_f1": oof_m_hd["macro_f1"],
        "hier_hard_oof_top1": oof_m_hd["top1_acc"],
        "hier_hard_oof_top3": oof_m_hd["top3_acc"],
        # 3b. End-to-End Hierarchical Soft Routing
        "hier_soft_f1_mean": float(fold_df["hier_soft_macro_f1"].mean()),
        "hier_soft_f1_std": float(fold_df["hier_soft_macro_f1"].std(ddof=0)),
        "hier_soft_top1_mean": float(fold_df["hier_soft_top1"].mean()),
        "hier_soft_top3_mean": float(fold_df["hier_soft_top3"].mean()),
        "hier_soft_oof_f1": oof_m_sf["macro_f1"],
        "hier_soft_oof_top1": oof_m_sf["top1_acc"],
        "hier_soft_oof_top3": oof_m_sf["top3_acc"],
        "hier_soft_oof_logloss": oof_m_sf["log_loss"],
        # 4. Flat Multi-Class Baseline
        "flat_f1_mean": float(fold_df["flat_macro_f1"].mean()),
        "flat_f1_std": float(fold_df["flat_macro_f1"].std(ddof=0)),
        "flat_top1_mean": float(fold_df["flat_top1"].mean()),
        "flat_top3_mean": float(fold_df["flat_top3"].mean()),
        "flat_oof_f1": oof_m_fl["macro_f1"],
        "flat_oof_top1": oof_m_fl["top1_acc"],
        "flat_oof_top3": oof_m_fl["top3_acc"],
        "flat_oof_logloss": oof_m_fl["log_loss"],
        # Key contrasts & propagation diagnostics
        "delta_soft_minus_flat_oof_f1": float(oof_m_sf["macro_f1"] - oof_m_fl["macro_f1"]),
        "delta_soft_minus_hard_oof_f1": float(oof_m_sf["macro_f1"] - oof_m_hd["macro_f1"]),
        "delta_soft_minus_hard_top3": float(oof_m_sf["top3_acc"] - oof_m_hd["top3_acc"]),
        "oracle_minus_soft_oof_f1": float(oof_m_or["macro_f1"] - oof_m_sf["macro_f1"]),
        "soft_rescued_images": int(err_soft["n_soft_rescued"]),
        "fit_time_flat_total_s": float(fold_df["fit_time_flat_s"].sum()),
        "fit_time_hier_total_s": float(fold_df["fit_time_hier_s"].sum()),
    }

    return PairedCVResult(
        experiment_name=experiment_name,
        cv_name=cv_name,
        model_family=model_family,
        feature_preset=feature_preset,
        n_features=int(n_features),
        eval_pos=eval_pos,
        classes=classes,
        genera=genera,
        fold_metrics=fold_df,
        summary=summary,
        oof_stage1_proba=oof_stage1,
        oof_oracle_proba=oof_oracle,
        oof_hier_hard_proba=oof_hard,
        oof_hier_soft_proba=oof_soft,
        oof_flat_proba=oof_flat,
        stage1_confusion_matrix=cm_stage1,
        error_decomp_hard=err_hard,
        error_decomp_soft=err_soft,
        error_decomp_flat=err_flat,
        per_genus_df=per_genus_df,
    )


def _exact_mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float | int]:
    """Two-sided exact binomial McNemar test plus continuity-corrected chi2."""
    ca = np.asarray(correct_a, dtype=bool)
    cb = np.asarray(correct_b, dtype=bool)
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": 0, "n01": 0, "n_discordant": 0, "chi2_cc": 0.0, "p_exact": 1.0}
    chi2_cc = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / n_disc)
    p_exact = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n10": n10,
        "n01": n01,
        "n_discordant": n_disc,
        "chi2_cc": chi2_cc,
        "p_exact": p_exact,
    }


def apply_holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni FWER adjustment preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.asarray([], dtype=np.float64)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj_sorted[rank] = running_max
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def compare_models_statistically(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    classes: np.ndarray,
    leaf_ids: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare Model A vs. Model B via image McNemar, leaf_id McNemar, & cluster bootstrap.

    Eliminates 4-shot intra-leaf pseudo-replication by aggregating independent physical
    leaves (``leaf_id``) for exact specimen-level McNemar and resampling whole ``leaf_id``
    clusters atomically in exact vectorized Macro-F1 / Top-1 block bootstrap.
    """
    y_t = np.asarray(y_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    lids = np.asarray(leaf_ids, dtype=object)
    pa = _normalize_proba_rows(proba_a)
    pb = _normalize_proba_rows(proba_b)

    class_to_int = {str(c): i for i, c in enumerate(cls.tolist())}
    y_idx = np.asarray([class_to_int[str(v)] for v in y_t.tolist()], dtype=np.int64)
    pred_a_idx = np.argmax(pa, axis=1)
    pred_b_idx = np.argmax(pb, axis=1)
    pred_a = cls[pred_a_idx]
    pred_b = cls[pred_b_idx]

    m_a = compute_classification_metrics(y_t, pa, cls)
    m_b = compute_classification_metrics(y_t, pb, cls)

    # 1. Image-level exact McNemar.
    mc_img = _exact_mcnemar(pred_a_idx == y_idx, pred_b_idx == y_idx)

    # 2. Specimen (leaf_id)-level exact McNemar (probability-averaged across each leaf's shots).
    uniq_leaves, inv_leaf = np.unique(lids, return_inverse=True)
    n_leaves = int(len(uniq_leaves))
    k_cls = int(len(cls))

    leaf_pa = np.zeros((n_leaves, k_cls), dtype=np.float64)
    leaf_pb = np.zeros((n_leaves, k_cls), dtype=np.float64)
    leaf_y = np.zeros(n_leaves, dtype=np.int64)

    # Per-cluster exact confusion counts for ultra-fast vectorized Macro-F1 bootstrap.
    tp_a = np.zeros((n_leaves, k_cls), dtype=np.float64)
    fp_a = np.zeros((n_leaves, k_cls), dtype=np.float64)
    fn_a = np.zeros((n_leaves, k_cls), dtype=np.float64)
    tp_b = np.zeros((n_leaves, k_cls), dtype=np.float64)
    fp_b = np.zeros((n_leaves, k_cls), dtype=np.float64)
    fn_b = np.zeros((n_leaves, k_cls), dtype=np.float64)
    corr_a_c = np.zeros(n_leaves, dtype=np.float64)
    corr_b_c = np.zeros(n_leaves, dtype=np.float64)
    cnt_c = np.zeros(n_leaves, dtype=np.float64)

    for i in range(len(y_idx)):
        c_i = int(inv_leaf[i])
        yt_i = int(y_idx[i])
        ya_i = int(pred_a_idx[i])
        yb_i = int(pred_b_idx[i])
        leaf_pa[c_i] += pa[i]
        leaf_pb[c_i] += pb[i]
        leaf_y[c_i] = yt_i
        cnt_c[c_i] += 1.0

        if ya_i == yt_i:
            tp_a[c_i, yt_i] += 1.0
            corr_a_c[c_i] += 1.0
        else:
            fp_a[c_i, ya_i] += 1.0
            fn_a[c_i, yt_i] += 1.0

        if yb_i == yt_i:
            tp_b[c_i, yt_i] += 1.0
            corr_b_c[c_i] += 1.0
        else:
            fp_b[c_i, yb_i] += 1.0
            fn_b[c_i, yt_i] += 1.0

    leaf_pred_a = np.argmax(leaf_pa, axis=1)
    leaf_pred_b = np.argmax(leaf_pb, axis=1)
    mc_leaf = _exact_mcnemar(leaf_pred_a == leaf_y, leaf_pred_b == leaf_y)

    # 3. Exact vectorized leaf_id block-bootstrap (B replicates via multinomial cluster weights).
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        n_leaves, np.full(n_leaves, 1.0 / float(n_leaves), dtype=np.float64), size=n_bootstrap
    ).astype(np.float64)

    tp_a_b = weights @ tp_a
    fp_a_b = weights @ fp_a
    fn_a_b = weights @ fn_a
    denom_a = 2.0 * tp_a_b + fp_a_b + fn_a_b
    f1_a_mat = np.divide(2.0 * tp_a_b, denom_a, out=np.zeros_like(denom_a), where=denom_a > 0.0)
    macro_f1_a_boot = f1_a_mat.mean(axis=1)

    tp_b_b = weights @ tp_b
    fp_b_b = weights @ fp_b
    fn_b_b = weights @ fn_b
    denom_b = 2.0 * tp_b_b + fp_b_b + fn_b_b
    f1_b_mat = np.divide(2.0 * tp_b_b, denom_b, out=np.zeros_like(denom_b), where=denom_b > 0.0)
    macro_f1_b_boot = f1_b_mat.mean(axis=1)

    delta_f1_boot = macro_f1_a_boot - macro_f1_b_boot

    tot_cnt_boot = weights @ cnt_c
    top1_a_boot = (weights @ corr_a_c) / tot_cnt_boot
    top1_b_boot = (weights @ corr_b_c) / tot_cnt_boot
    delta_top1_boot = top1_a_boot - top1_b_boot

    def _boot_p(deltas: np.ndarray) -> float:
        if np.all(deltas == 0.0):
            return 1.0
        n_le = int(np.sum(deltas <= 0.0))
        n_ge = int(np.sum(deltas >= 0.0))
        return float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_bootstrap + 1.0)))

    return {
        "n_images": int(len(y_t)),
        "n_leaves": n_leaves,
        "macro_f1_a": m_a["macro_f1"],
        "macro_f1_b": m_b["macro_f1"],
        "delta_macro_f1": float(m_a["macro_f1"] - m_b["macro_f1"]),
        "delta_f1_ci95_low": float(np.percentile(delta_f1_boot, 2.5)),
        "delta_f1_ci95_high": float(np.percentile(delta_f1_boot, 97.5)),
        "p_boot_macro_f1": _boot_p(delta_f1_boot),
        "top1_a": m_a["top1_acc"],
        "top1_b": m_b["top1_acc"],
        "delta_top1": float(m_a["top1_acc"] - m_b["top1_acc"]),
        "delta_top1_ci95_low": float(np.percentile(delta_top1_boot, 2.5)),
        "delta_top1_ci95_high": float(np.percentile(delta_top1_boot, 97.5)),
        "p_boot_top1": _boot_p(delta_top1_boot),
        "top3_a": m_a["top3_acc"],
        "top3_b": m_b["top3_acc"],
        "delta_top3": float(m_a["top3_acc"] - m_b["top3_acc"]),
        "img_n10": int(mc_img["n10"]),
        "img_n01": int(mc_img["n01"]),
        "p_mcnemar_img": float(mc_img["p_exact"]),
        "leaf_top1_a": float(np.mean(leaf_pred_a == leaf_y)),
        "leaf_top1_b": float(np.mean(leaf_pred_b == leaf_y)),
        "leaf_n10": int(mc_leaf["n10"]),
        "leaf_n01": int(mc_leaf["n01"]),
        "p_mcnemar_leaf": float(mc_leaf["p_exact"]),
    }
