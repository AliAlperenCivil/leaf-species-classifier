"""Specimen-level evaluation, probability calibration (ECE), and forensic error slicing.

Strictly pure evaluation utilities (never accesses split partitions directly). Used during
Phase-4 locked test reporting to characterize per-species metrics, specimen (``leaf_id``)
probability averaging, seen-vs-unseen tree generalization, lighting slices, and ECE.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.evaluation.metrics import compute_classification_metrics
from src.models.estimators import _normalize_proba_rows
from src.models.hierarchical import infer_genus_from_species


def compute_specimen_level_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
    leaf_ids: np.ndarray,
) -> dict[str, float | int]:
    """Aggregate shot probabilities per physical ``leaf_id`` and score specimen-level metrics."""
    y_t = np.asarray(y_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    lids = np.asarray(leaf_ids, dtype=object)
    proba = _normalize_proba_rows(y_proba)

    uniq_leaves, inv = np.unique(lids, return_inverse=True)
    n_leaves = int(len(uniq_leaves))
    k_cls = int(len(cls))

    leaf_proba = np.zeros((n_leaves, k_cls), dtype=np.float64)
    leaf_counts = np.zeros(n_leaves, dtype=np.float64)
    leaf_y = np.empty(n_leaves, dtype=object)
    seen = np.zeros(n_leaves, dtype=bool)

    for i in range(len(y_t)):
        c_i = int(inv[i])
        leaf_proba[c_i] += proba[i]
        leaf_counts[c_i] += 1.0
        if not seen[c_i]:
            leaf_y[c_i] = y_t[i]
            seen[c_i] = True
        elif leaf_y[c_i] != y_t[i]:
            raise ValueError(f"Physical leaf_id {uniq_leaves[c_i]!r} has conflicting species labels!")

    leaf_proba /= leaf_counts[:, None]
    metrics = compute_classification_metrics(leaf_y, leaf_proba, cls)
    return {
        "n_leaves": n_leaves,
        "leaf_macro_f1": metrics["macro_f1"],
        "leaf_weighted_f1": metrics["weighted_f1"],
        "leaf_top1_acc": metrics["top1_acc"],
        "leaf_top3_acc": metrics["top3_acc"],
        "leaf_log_loss": metrics["log_loss"],
    }


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute equal-width Expected Calibration Error (ECE) and reliability diagram bins."""
    y_t = np.asarray(y_true, dtype=object)
    cls = np.asarray(classes, dtype=object)
    proba = _normalize_proba_rows(y_proba)

    confs = np.max(proba, axis=1)
    preds = cls[np.argmax(proba, axis=1)]
    correct = (preds == y_t).astype(np.float64)
    n_total = float(len(y_t))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0

    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_c = float(confs[mask].mean())
            emp_acc = float(correct[mask].mean())
            gap = abs(emp_acc - mean_c)
            ece += (cnt / n_total) * gap
        else:
            mean_c = float("nan")
            emp_acc = float("nan")
            gap = 0.0
        rows.append(
            {
                "bin_idx": b,
                "bin_low": lo,
                "bin_high": hi,
                "n_samples": cnt,
                "mean_confidence": mean_c,
                "empirical_accuracy": emp_acc,
                "abs_gap": gap,
            }
        )
    return float(ece), pd.DataFrame(rows)


def build_per_species_test_table(
    eval_df: pd.DataFrame,
    train_df: pd.DataFrame,
    classes: np.ndarray,
    oracle_proba: np.ndarray,
    hier_soft_proba: np.ndarray,
    flat_proba: np.ndarray,
) -> pd.DataFrame:
    """Build complete 33-species locked-test metrics including unseen-tree counts & leaf recall."""
    cls = np.asarray(classes, dtype=object)
    y_sp = eval_df["species"].to_numpy(dtype=object)
    lids = eval_df["leaf_id"].to_numpy(dtype=object)
    trees = eval_df["tree_id"].to_numpy(dtype=object)
    train_trees = set(train_df["tree_id"].astype(str).unique().tolist())

    p_or = _normalize_proba_rows(oracle_proba)
    p_sf = _normalize_proba_rows(hier_soft_proba)
    p_fl = _normalize_proba_rows(flat_proba)

    pred_or = cls[np.argmax(p_or, axis=1)]
    pred_sf = cls[np.argmax(p_sf, axis=1)]
    pred_fl = cls[np.argmax(p_fl, axis=1)]

    sf_p, sf_r, sf_f1, _ = precision_recall_fscore_support(
        y_sp, pred_sf, labels=cls, average=None, zero_division=0
    )
    _, _, fl_f1, _ = precision_recall_fscore_support(
        y_sp, pred_fl, labels=cls, average=None, zero_division=0
    )
    _, _, or_f1, _ = precision_recall_fscore_support(
        y_sp, pred_or, labels=cls, average=None, zero_division=0
    )

    # Precompute leaf-level probability-averaged predictions.
    uniq_leaves, inv = np.unique(lids, return_inverse=True)
    leaf_p = np.zeros((len(uniq_leaves), len(cls)), dtype=np.float64)
    leaf_true = np.empty(len(uniq_leaves), dtype=object)
    for i in range(len(y_sp)):
        c_i = int(inv[i])
        leaf_p[c_i] += p_sf[i]
        leaf_true[c_i] = y_sp[i]
    leaf_pred = cls[np.argmax(leaf_p, axis=1)]

    rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(cls.tolist()):
        sp_s = str(sp)
        genus = str(infer_genus_from_species(np.array([sp_s], dtype=object))[0])
        m = y_sp == sp_s
        sp_trees = trees[m].astype(str)
        unseen_img = int(sum(1 for t in sp_trees.tolist() if t not in train_trees))

        leaf_m = leaf_true == sp_s
        leaf_rec = float(np.mean(leaf_pred[leaf_m] == sp_s)) if np.any(leaf_m) else 0.0

        err_m = m & (pred_sf != sp_s)
        top_conf = "none"
        if np.any(err_m):
            vc = pd.Series(pred_sf[err_m].astype(str)).value_counts()
            top_conf = f"{vc.index[0]} ({int(vc.iloc[0])})"

        rows.append(
            {
                "genus": genus,
                "species": sp_s,
                "n_test_images": int(m.sum()),
                "n_test_leaves": int(leaf_m.sum()),
                "n_test_trees": int(len(np.unique(sp_trees))),
                "n_unseen_tree_images": unseen_img,
                "oracle_f1": float(or_f1[idx]),
                "hier_soft_precision": float(sf_p[idx]),
                "hier_soft_recall": float(sf_r[idx]),
                "hier_soft_f1": float(sf_f1[idx]),
                "flat_f1": float(fl_f1[idx]),
                "delta_soft_minus_flat_f1": float(sf_f1[idx] - fl_f1[idx]),
                "leaf_level_recall": leaf_rec,
                "n_soft_errors": int(err_m.sum()),
                "top_confused_with": top_conf,
            }
        )

    return pd.DataFrame(rows).sort_values(["genus", "species"]).reset_index(drop=True)


def extract_top_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    top_n: int = 15,
) -> pd.DataFrame:
    """Rank the most frequent (true_species -> pred_species) confusions with error taxonomy."""
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    err_mask = yt != yp
    n_err = int(err_mask.sum())
    if n_err == 0:
        return pd.DataFrame(
            columns=[
                "true_species",
                "pred_species",
                "true_genus",
                "pred_genus",
                "error_type",
                "count",
                "share_of_all_errors",
            ]
        )

    yt_e = yt[err_mask]
    yp_e = yp[err_mask]
    gt_e = infer_genus_from_species(yt_e)
    gp_e = infer_genus_from_species(yp_e)

    df_err = pd.DataFrame(
        {
            "true_species": yt_e.astype(str),
            "pred_species": yp_e.astype(str),
            "true_genus": gt_e.astype(str),
            "pred_genus": gp_e.astype(str),
        }
    )
    grouped = (
        df_err.groupby(["true_species", "pred_species", "true_genus", "pred_genus"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["count", "true_species", "pred_species"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    grouped["error_type"] = np.where(
        grouped["true_genus"] != grouped["pred_genus"],
        "Type-I Cross-Genus",
        "Type-II Intra-Genus Sibling",
    )
    grouped["share_of_all_errors"] = grouped["count"].astype(np.float64) / float(n_err)
    return grouped[
        [
            "true_species",
            "pred_species",
            "true_genus",
            "pred_genus",
            "error_type",
            "count",
            "share_of_all_errors",
        ]
    ]


def summarize_error_slices(
    eval_df: pd.DataFrame,
    train_df: pd.DataFrame,
    y_proba: np.ndarray,
    classes: np.ndarray,
    *,
    tau_warn: float,
) -> pd.DataFrame:
    """Slice test accuracy & error taxonomy by tree visibility, lighting, and confidence band."""
    cls = np.asarray(classes, dtype=object)
    proba = _normalize_proba_rows(y_proba)
    y_sp = eval_df["species"].to_numpy(dtype=object)
    y_gen = eval_df["genus"].to_numpy(dtype=object)
    lids = eval_df["leaf_id"].to_numpy(dtype=object)
    trees = eval_df["tree_id"].astype(str).to_numpy()
    train_trees = set(train_df["tree_id"].astype(str).unique().tolist())

    max_p = np.max(proba, axis=1)
    pred_sp = cls[np.argmax(proba, axis=1)]
    pred_gen = infer_genus_from_species(pred_sp)
    n_total = float(len(eval_df))

    # Top-3 hit vector per sample.
    k = min(3, len(cls))
    top3_idx = np.argsort(proba, axis=1)[:, -k:]
    cls_to_i = {str(c): i for i, c in enumerate(cls.tolist())}
    y_idx = np.asarray([cls_to_i[str(v)] for v in y_sp.tolist()], dtype=np.int64)
    in_top3 = np.any(top3_idx == y_idx[:, None], axis=1)

    slice_defs: list[tuple[str, str, np.ndarray]] = []
    seen_tree_mask = np.asarray([t in train_trees for t in trees.tolist()], dtype=bool)
    slice_defs.append(("tree_visibility", "seen_tree_new_leaf", seen_tree_mask))
    slice_defs.append(("tree_visibility", "unseen_tree_id", ~seen_tree_mask))

    if "lighting_hint" in eval_df.columns:
        for lh in sorted(eval_df["lighting_hint"].astype(str).unique().tolist()):
            slice_defs.append(
                ("lighting_hint", lh, eval_df["lighting_hint"].astype(str).to_numpy() == lh)
            )

    hi_mask = max_p >= float(tau_warn)
    slice_defs.append(("confidence_band", f"high_conf (>= {tau_warn:.3f})", hi_mask))
    slice_defs.append(("confidence_band", f"low_conf_warning (< {tau_warn:.3f})", ~hi_mask))

    rows: list[dict[str, Any]] = []
    for grp, name, mask in slice_defs:
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        is_err = (pred_sp != y_sp) & mask
        t1 = int((is_err & (pred_gen != y_gen)).sum())
        t2 = int((is_err & (pred_gen == y_gen)).sum())
        rows.append(
            {
                "slice_group": grp,
                "slice_name": name,
                "n_images": cnt,
                "image_share": float(cnt / n_total),
                "n_leaves": int(len(np.unique(lids[mask]))),
                "n_errors": int(is_err.sum()),
                "top1_acc": float(accuracy_score(y_sp[mask], pred_sp[mask])),
                "top3_acc": float(np.mean(in_top3[mask])),
                "mean_confidence": float(np.mean(max_p[mask])),
                "type1_genus_err": t1,
                "type2_sibling_err": t2,
            }
        )
    return pd.DataFrame(rows)
