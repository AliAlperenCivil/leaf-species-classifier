"""Stage-4 CLI: Final Full-Train Model Training, Verified model_card.json, & One-Time Locked Test Evaluation.

Strictly executes the frozen ADR-09 model registry with ZERO hyperparameter CLI flags:
  1. Computes train-OOF low-confidence warning threshold (tau_train*) strictly on train.
  2. Fits frozen models on 100% of train (3,539 images, 883 physical leaves).
  3. Serializes local .joblib binaries (gitignored) + portable models/model_card.json
     with SHA-256 integrity locks.
  4. Reloads binaries through load_verified_model() (zero-TOCTOU SHA-256 pre-load gate).
  5. Performs the SINGLE authorized locked-test evaluation (get_locked_test_df(..., allow_locked_test=True),
     888 images / 221 unique physical leaves) + live raw-JPEG end-to-end parity verification.
  6. Exports 6 report tables (CSV + Markdown + optional LaTeX) and 3 publication-grade 300 DPI PNGs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    CHAMPION_MODEL_FILENAME,
    COLORFREE_MODEL_FILENAME,
    DEFAULT_LEAFSNAP_ROOT,
    FEATURES_CACHE_PATH,
    FLAT_BASELINE_FILENAME,
    MODEL_CARD_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
    REPORTS_TABLES_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.data.splits import (  # noqa: E402
    compute_manifest_sha256,
    get_locked_test_df,
    get_train_df,
    iter_leaf_cv_splits,
    load_split_manifest,
)
from src.evaluation.error_analysis import (  # noqa: E402
    build_per_species_test_table,
    compute_expected_calibration_error,
    compute_specimen_level_metrics,
    extract_top_confused_pairs,
    summarize_error_slices,
)
from src.evaluation.metrics import (  # noqa: E402
    apply_holm_bonferroni,
    compare_models_statistically,
    compute_classification_metrics,
    decompose_hierarchical_errors,
    run_paired_cv_experiment,
    summarize_per_genus_specialists,
)
from src.evaluation.reporting import export_report_table, save_report_figure  # noqa: E402
from src.features.extractors import (  # noqa: E402
    extract_leaf_features,
    load_feature_cache,
    select_feature_indices,
)
from src.models import (  # noqa: E402
    HierarchicalLeafClassifier,
    align_proba_columns,
    build_classical_estimator,
    compute_train_oof_confidence_threshold,
    fit_with_optional_groups,
    load_verified_model,
    save_verified_model_bundle,
    validate_model_card,
)


def _build_frozen_hierarchical(family: str, preset: str, seed: int, n_jobs: int) -> HierarchicalLeafClassifier:
    s1 = build_classical_estimator(family, feature_preset=preset, seed=seed, n_jobs=n_jobs)
    s2 = build_classical_estimator(family, feature_preset=preset, seed=seed, n_jobs=n_jobs)
    return HierarchicalLeafClassifier(stage1_estimator=s1, stage2_estimator=s2, routing="soft")


def _plot_locked_test_comparison(
    bench_df: pd.DataFrame,
    per_genus_df: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Plot 2-panel locked test generalization & per-genus specialist breakdown."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.12, 1.05]}
    )

    # Panel A: Train 5-Fold OOF vs Locked Test Image (n=888) vs Locked Test Specimen (n=221).
    key_models = [
        ("primary_hierarchical_all112", "Hier-Soft\nSoftVote (112)"),
        ("matched_flat_all112", "Flat-33\nSoftVote (112)"),
        ("single_svm_rbf_tuned_hier_all112", "Hier-Soft\nRBF-SVM* (112)"),
        ("colorfree_hierarchical_smt96", "Hier-Soft\nColor-Free (96)"),
        ("colorfree_flat_smt96", "Flat-33\nColor-Free (96)"),
    ]
    sub_rows = [bench_df.loc[bench_df["model_key"] == k].iloc[0] for k, _ in key_models]
    labels_a = [lbl for _, lbl in key_models]

    x = np.arange(len(key_models))
    w = 0.25
    tr_f1 = [float(r["train_oof_macro_f1"]) for r in sub_rows]
    te_img_f1 = [float(r["test_image_macro_f1"]) for r in sub_rows]
    te_leaf_f1 = [float(r["test_leaf_macro_f1"]) for r in sub_rows]

    b1 = ax1.bar(x - w, tr_f1, width=w, color="#8d99ae", label="Train 5-Fold OOF (n=3,539)")
    b2 = ax1.bar(x, te_img_f1, width=w, color="#2a9d8f", label="Locked Test Image (n=888)")
    b3 = ax1.bar(x + w, te_leaf_f1, width=w, color="#1d3557", label="Locked Test Leaf (n=221)")

    for bars, col in ((b1, "#4a5568"), (b2, "#1b4332"), (b3, "#1d3557")):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=col,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.5)
    ax1.set_ylim(0.84, 1.015)
    ax1.set_ylabel("33-Class Species Macro-F1")
    ax1.set_title("A. Train 5-Fold OOF vs. One-Time Locked Test Generalization", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=8.0)

    # Panel B: Per-Genus Locked Test F1 (Oracle vs Hier-Soft vs Flat) + T1/T2 errors.
    pg = per_genus_df.copy().reset_index(drop=True)
    xb = np.arange(len(pg))
    wb = 0.25
    ax2.bar(xb - wb, pg["oracle_species_macro_f1"], width=wb, color="#e76f51", label="Stage-2 Oracle F1")
    ax2.bar(xb, pg["hier_soft_macro_f1"], width=wb, color="#2a9d8f", label="2-Stage Soft E2E F1")
    ax2.bar(xb + wb, pg["flat_macro_f1"], width=wb, color="#8d99ae", label="Flat 33-Class F1")

    for i, row in pg.iterrows():
        t1 = int(row["soft_type1_genus_err"])
        t2 = int(row["soft_type2_sibling_err"])
        top_y = max(
            float(row["oracle_species_macro_f1"]),
            float(row["hier_soft_macro_f1"]),
            float(row["flat_macro_f1"]),
        )
        ax2.text(
            i,
            top_y + 0.010,
            f"Err: T1={t1} / T2={t2}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1d3557",
            fontweight="bold",
        )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(
        [f"{r['genus']}\n({int(r['n_species'])} sp, n={int(r['n_samples'])})" for _, r in pg.iterrows()],
        fontsize=8.6,
    )
    ax2.set_ylim(0.80, 1.055)
    ax2.set_ylabel("Per-Genus Species Macro-F1 (Global-FP Aware)")
    ax2.set_title("B. Locked Test Per-Genus Breakdown (T1=Cross-Genus, T2=Sibling)", fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=8.2)

    fig.suptitle(
        "Stage-4 One-Time Locked Test Evaluation (888 Images, 221 Physical Leaves, 0 leaf_id Overlap)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage4_locked_test_comparison.png", figures_dir=figures_dir)


def _plot_species_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    genera: np.ndarray,
    figures_dir: Path,
) -> Path:
    """Plot taxonomically ordered 33x33 locked-test confusion matrix with genus block boxes."""
    sns.set_theme(style="white", context="paper", font_scale=0.92)
    ordered_classes = np.sort(np.asarray(classes, dtype=object))
    cm = confusion_matrix(y_true, y_pred, labels=ordered_classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm.astype(np.float64) * 100.0,
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    annot = np.full(cm.shape, "", dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            if cm[r, c] > 0:
                annot[r, c] = str(int(cm[r, c]))

    short_labels = [
        f"{str(sp).split()[0][0]}. {' '.join(str(sp).split()[1:])}" for sp in ordered_classes.tolist()
    ]

    fig, ax = plt.subplots(figsize=(14.0, 12.2))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.35,
        linecolor="#e5e7eb",
        annot_kws={"size": 7.4, "weight": "bold"},
        cbar_kws={"label": "Row Recall (%)", "shrink": 0.82},
        ax=ax,
    )

    # Draw genus block outlines so Type-I (outside box) vs Type-II (inside box) errors stand out.
    start = 0
    for g in sorted(str(x) for x in genera.tolist()):
        cnt = sum(1 for sp in ordered_classes.tolist() if str(sp).startswith(g + " "))
        if cnt > 0:
            rect = patches.Rectangle(
                (start, start),
                cnt,
                cnt,
                linewidth=2.0,
                edgecolor="#e76f51",
                facecolor="none",
            )
            ax.add_patch(rect)
            start += cnt

    ax.set_xlabel("Predicted Species (2-Stage Hierarchical Soft Champion)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Species (Grouped by Genus — Orange Boxes = Intra-Genus Blocks)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Stage-4 Locked Test 33×33 Species Confusion Matrix (Raw Image Counts Inside Cells, n = 888)",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="x", rotation=55, labelsize=8.0)
    ax.tick_params(axis="y", rotation=0, labelsize=8.2)
    fig.tight_layout()
    return save_report_figure(fig, "stage4_species_confusion_matrix.png", figures_dir=figures_dir)


def _plot_error_and_calibration(
    per_species_df: pd.DataFrame,
    bins_df: pd.DataFrame,
    ece: float,
    tau_warn: float,
    hi_acc: float,
    lo_acc: float,
    hi_cov: float,
    figures_dir: Path,
) -> Path:
    """Plot 2-panel 33-species F1 ranking & reliability diagram with train-derived tau_warn."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=0.98)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 9.2), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )

    # Panel A: All 33 species sorted by Locked Test Hier-Soft F1.
    sp_sorted = per_species_df.sort_values(["hier_soft_f1", "flat_f1"], ascending=[True, True]).reset_index(drop=True)
    genus_colors = {
        "Acer": "#264653",
        "Betula": "#e76f51",
        "Prunus": "#2a9d8f",
        "Tilia": "#e9c46a",
        "Ulmus": "#457b9d",
    }
    y = np.arange(len(sp_sorted))
    colors = [genus_colors[str(g)] for g in sp_sorted["genus"]]

    ax1.barh(y, sp_sorted["hier_soft_f1"], height=0.68, color=colors, alpha=0.90, edgecolor="white")
    ax1.scatter(
        sp_sorted["flat_f1"],
        y,
        color="#111827",
        marker="|",
        s=70,
        linewidths=1.8,
        zorder=5,
        label="Flat-33 Baseline F1",
    )

    for yi, row in sp_sorted.iterrows():
        v = float(row["hier_soft_f1"])
        ax1.text(
            min(0.992, v) - 0.008,
            yi,
            f"{v:.2f}",
            va="center",
            ha="right",
            fontsize=7.2,
            color="white",
            fontweight="bold",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(sp_sorted["species"], fontsize=8.0)
    ax1.set_xlim(0.55, 1.02)
    ax1.set_xlabel("Locked Test Species F1 (n = 888 Images)")
    ax1.set_title("A. All 33 Species Locked Test F1 (Bars = Hier-Soft, Ticks = Flat-33)", fontweight="bold")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=gen) for gen, col in genus_colors.items()
    ] + [
        plt.Line2D([0], [0], color="#111827", marker="|", linestyle="None", markersize=9, markeredgewidth=2, label="Flat-33 F1")
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=True, fontsize=8.2)

    # Panel B: Reliability diagram + bin sample histogram + train-derived tau_warn.
    ax2.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#6b7280", linewidth=1.4, label="Perfect Calibration (y = x)")
    valid = bins_df[bins_df["n_samples"] > 0].copy()
    sizes = 35.0 + 380.0 * (valid["n_samples"].to_numpy(dtype=np.float64) / float(bins_df["n_samples"].sum()))

    ax2.plot(
        valid["mean_confidence"],
        valid["empirical_accuracy"],
        color="#2a9d8f",
        linewidth=2.0,
        zorder=3,
        label="Hier-Soft Champion",
    )
    ax2.scatter(
        valid["mean_confidence"],
        valid["empirical_accuracy"],
        s=sizes,
        color="#2a9d8f",
        edgecolor="#1d3557",
        linewidth=1.0,
        zorder=4,
    )
    for _, brow in valid.iterrows():
        if int(brow["n_samples"]) >= 5:
            ax2.annotate(
                f"n={int(brow['n_samples'])}",
                (float(brow["mean_confidence"]), float(brow["empirical_accuracy"])),
                textcoords="offset points",
                xytext=(-6, 8),
                fontsize=7.6,
                color="#1d3557",
            )

    ax2.axvline(
        tau_warn,
        color="#e63946",
        linestyle=":",
        linewidth=2.0,
        label=f"Train-OOF Warning Threshold τ* = {tau_warn:.3f}",
    )

    # Secondary bar overlay for bin count density at the bottom of Panel B.
    ax2_cnt = ax2.twinx()
    centers = 0.5 * (bins_df["bin_low"] + bins_df["bin_high"])
    ax2_cnt.bar(centers, bins_df["n_samples"], width=0.085, color="#cbd5e1", alpha=0.35, zorder=1)
    ax2_cnt.set_ylabel("Locked Test Sample Count per Bin", color="#64748b", fontsize=8.8)
    ax2_cnt.tick_params(axis="y", colors="#64748b", labelsize=8.0)
    ax2_cnt.set_ylim(0, max(100, int(bins_df["n_samples"].max() * 2.2)))
    ax2_cnt.grid(False)

    ax2.text(
        0.04,
        0.86,
        f"Locked Test ECE = {ece:.4f}\n"
        f"High-Conf (p ≥ {tau_warn:.3f}): Acc = {hi_acc * 100:.2f}% (cov {hi_cov * 100:.1f}%)\n"
        f"Low-Conf  (p < {tau_warn:.3f}): Acc = {lo_acc * 100:.2f}%",
        transform=ax2.transAxes,
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_xlabel("Predicted Max Species Probability (Confidence)")
    ax2.set_ylabel("Empirical Locked Test Accuracy")
    ax2.set_title("B. Probability Calibration (Reliability Diagram & τ_train*)", fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True, fontsize=8.2)

    fig.suptitle(
        "Stage-4 Locked Test Per-Species Performance & Probability Calibration Diagnostics (n = 888)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(
        fig, "stage4_error_and_calibration_analysis.png", figures_dir=figures_dir
    )


def run_stage4_final_evaluation(
    manifest_path: Path = SPLIT_MANIFEST_PATH,
    features_path: Path = FEATURES_CACHE_PATH,
    leafsnap_root: Path = DEFAULT_LEAFSNAP_ROOT,
    models_dir: Path = MODELS_DIR,
    model_card_path: Path = MODEL_CARD_PATH,
    tables_dir: Path = REPORTS_TABLES_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    n_jobs: int = -1,
    n_bootstrap: int = 5000,
    export_latex: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train frozen ADR-09 models on full train and execute ONE-TIME locked test evaluation."""
    t0_all = time.perf_counter()
    print(f"[Stage 4] Loading locked manifest: {manifest_path}", flush=True)
    has_raw_images = (Path(leafsnap_root) / "leafsnap-dataset-images.txt").is_file()
    manifest_df = load_split_manifest(
        manifest_path,
        leafsnap_root=leafsnap_root if has_raw_images else None,
        verify_files=False,
    )
    manifest_sha = compute_manifest_sha256(manifest_path)

    cache = load_feature_cache(features_path, expected_manifest_sha256=manifest_sha)
    manifest_fids = manifest_df["file_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(cache["file_ids"], manifest_fids):
        raise ValueError("Feature cache file_id ordering does not match split_manifest.csv!")

    train_mask = manifest_df["split"].to_numpy() == "train"
    test_mask = manifest_df["split"].to_numpy() == "test"

    train_df = get_train_df(manifest_df)
    X_train = np.ascontiguousarray(cache["X"][train_mask], dtype=np.float64)
    X_test = np.ascontiguousarray(cache["X"][test_mask], dtype=np.float64)
    del cache

    y_sp_tr = train_df["species"].to_numpy(dtype=object)
    y_gen_tr = train_df["genus"].to_numpy(dtype=object)
    leaf_tr = train_df["leaf_id"].to_numpy(dtype=object)

    classes = np.sort(np.unique(y_sp_tr))
    genera = np.sort(np.unique(y_gen_tr))
    species_to_genus = {
        str(sp): str(gen)
        for sp, gen in train_df[["species", "genus"]].drop_duplicates().itertuples(index=False)
    }

    # ------------------------------------------------------------------
    # Step 1: Strictly Train-Only 5-Fold OOF Confidence Threshold (tau_train*)
    # ------------------------------------------------------------------
    print("[Stage 4] Step 1: Computing train-OOF confidence threshold tau* (0 test access)...", flush=True)
    leaf_splits = list(iter_leaf_cv_splits(train_df))
    cv_all = run_paired_cv_experiment(
        X_train=X_train,
        train_df=train_df,
        splits=leaf_splits,
        flat_estimator=build_classical_estimator("soft_vote_classical", "all_features", RANDOM_STATE, n_jobs),
        hier_estimator=_build_frozen_hierarchical("soft_vote_classical", "all_features", RANDOM_STATE, n_jobs),
        experiment_name="stage4_train_oof_all112",
        cv_name="leaf_id_5fold",
        model_family="soft_vote_classical",
        feature_preset="all_features",
        n_features=int(len(select_feature_indices("all_features"))),
        inner_group_col="leaf_id",
    )
    cv_cf = run_paired_cv_experiment(
        X_train=X_train,
        train_df=train_df,
        splits=leaf_splits,
        flat_estimator=build_classical_estimator("soft_vote_classical", "shape_margin_texture", RANDOM_STATE, n_jobs),
        hier_estimator=_build_frozen_hierarchical("soft_vote_classical", "shape_margin_texture", RANDOM_STATE, n_jobs),
        experiment_name="stage4_train_oof_smt96",
        cv_name="leaf_id_5fold",
        model_family="soft_vote_classical",
        feature_preset="shape_margin_texture",
        n_features=int(len(select_feature_indices("shape_margin_texture"))),
        inner_group_col="leaf_id",
    )
    # Read Stage-3 OOF reference for svm_rbf_tuned if already frozen, avoiding redundant nested CV.
    stage3_csv = Path(tables_dir) / "stage3_cv_main_benchmark.csv"
    svm_train_oof_f1: float | None = None
    if stage3_csv.is_file():
        s3_df = pd.read_csv(stage3_csv)
        hit = s3_df[
            (s3_df["feature_preset"] == "all_features")
            & (s3_df["model_family"] == "svm_rbf_tuned")
        ]
        if not hit.empty:
            svm_train_oof_f1 = float(hit.iloc[0]["hier_soft_oof_f1"])
    if svm_train_oof_f1 is None:
        cv_svm = run_paired_cv_experiment(
            X_train=X_train,
            train_df=train_df,
            splits=leaf_splits,
            flat_estimator=build_classical_estimator("svm_rbf_tuned", "all_features", RANDOM_STATE, n_jobs),
            hier_estimator=_build_frozen_hierarchical("svm_rbf_tuned", "all_features", RANDOM_STATE, n_jobs),
            experiment_name="stage4_train_oof_svm_tuned_all112",
            cv_name="leaf_id_5fold",
            model_family="svm_rbf_tuned",
            feature_preset="all_features",
            n_features=int(len(select_feature_indices("all_features"))),
            inner_group_col="leaf_id",
        )
        svm_train_oof_f1 = float(cv_svm.summary["hier_soft_oof_f1"])

    tau_info_all = compute_train_oof_confidence_threshold(
        y_sp_tr[cv_all.eval_pos], cv_all.oof_hier_soft_proba, cv_all.classes, target_precision=0.98
    )
    tau_info_cf = compute_train_oof_confidence_threshold(
        y_sp_tr[cv_cf.eval_pos], cv_cf.oof_hier_soft_proba, cv_cf.classes, target_precision=0.98
    )
    train_oof_ece_all, _ = compute_expected_calibration_error(
        y_sp_tr[cv_all.eval_pos], cv_all.oof_hier_soft_proba, cv_all.classes
    )
    print(
        f"  Train-OOF tau* (all_features, target>=98%): tau={tau_info_all['tau_warn']:.3f} "
        f"(OOF cov={tau_info_all['train_oof_coverage']*100:.1f}%, "
        f"hi_acc={tau_info_all['train_oof_high_conf_accuracy']*100:.2f}%, ECE={train_oof_ece_all:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Fit Frozen ADR-09 Models on 100% of Train (3,539 images, 883 leaves)
    # ------------------------------------------------------------------
    print("[Stage 4] Step 2: Training frozen ADR-09 models on 100% of train (3,539 images)...", flush=True)
    t_fit = time.perf_counter()
    prim_hier = _build_frozen_hierarchical("soft_vote_classical", "all_features", RANDOM_STATE, n_jobs)
    prim_hier.fit(X_train, y_sp_tr, y_genus=y_gen_tr, groups=leaf_tr)

    matched_flat = build_classical_estimator("soft_vote_classical", "all_features", RANDOM_STATE, n_jobs)
    fit_with_optional_groups(matched_flat, X_train, y_sp_tr, groups=leaf_tr)

    cf_hier = _build_frozen_hierarchical("soft_vote_classical", "shape_margin_texture", RANDOM_STATE, n_jobs)
    cf_hier.fit(X_train, y_sp_tr, y_genus=y_gen_tr, groups=leaf_tr)

    cf_flat = build_classical_estimator("soft_vote_classical", "shape_margin_texture", RANDOM_STATE, n_jobs)
    fit_with_optional_groups(cf_flat, X_train, y_sp_tr, groups=leaf_tr)

    svm_hier = _build_frozen_hierarchical("svm_rbf_tuned", "all_features", RANDOM_STATE, n_jobs)
    svm_hier.fit(X_train, y_sp_tr, y_genus=y_gen_tr, groups=leaf_tr)
    print(f"  Full-train training finished in {time.perf_counter() - t_fit:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Serialize Verified Local .joblib Artifacts & Initial model_card.json
    # ------------------------------------------------------------------
    print(f"[Stage 4] Step 3: Saving SHA-256 locked artifacts to {models_dir}...", flush=True)
    artifacts_payload = {
        "primary_hierarchical": {
            "model": prim_hier,
            "filename": CHAMPION_MODEL_FILENAME,
            "architecture": "two_stage_hierarchical",
            "model_family": "soft_vote_classical",
            "feature_preset": "all_features",
            "n_features": 112,
            "routing": "soft",
            "description": "ADR-09 Primary Champion: 2-Stage Hierarchical Soft-Routed Classical Soft-Voting Ensemble (LogReg + Shrinkage-LDA + GroupCalibrated RBF-SVM + LightGBM) on 112 mask-isolated features.",
        },
        "matched_flat_baseline": {
            "model": matched_flat,
            "filename": FLAT_BASELINE_FILENAME,
            "architecture": "flat_multiclass",
            "model_family": "soft_vote_classical",
            "feature_preset": "all_features",
            "n_features": 112,
            "routing": None,
            "description": "ADR-09 Matched Flat 33-Class Baseline: Classical Soft-Voting Ensemble on identical 112 mask-isolated features.",
        },
        "colorfree_hierarchical": {
            "model": cf_hier,
            "filename": COLORFREE_MODEL_FILENAME,
            "architecture": "two_stage_hierarchical",
            "model_family": "soft_vote_classical",
            "feature_preset": "shape_margin_texture",
            "n_features": 96,
            "routing": "soft",
            "description": "ADR-06/ADR-09 Color-Free Backbone: 2-Stage Hierarchical Soft-Routed Classical Soft-Voting Ensemble on 96 illumination/color-free shape, margin, and texture features.",
        },
    }
    confidence_thresholds = {
        "primary_hierarchical": tau_info_all,
        "colorfree_hierarchical": tau_info_cf,
    }
    card = save_verified_model_bundle(
        artifacts_payload,
        default_artifact_key="primary_hierarchical",
        manifest_sha256=manifest_sha,
        genera=[str(g) for g in genera.tolist()],
        classes=[str(c) for c in classes.tolist()],
        species_to_genus=species_to_genus,
        confidence_thresholds=confidence_thresholds,
        metrics_summary={"status": "trained_pending_locked_test"},
        models_dir=models_dir,
        model_card_path=model_card_path,
        overwrite=overwrite,
    )

    # Reload strictly through SHA-256 verified loader before evaluating locked test.
    prim_hier_loaded, _, _ = load_verified_model(
        "primary_hierarchical", model_card_path=model_card_path, models_dir=models_dir
    )
    matched_flat_loaded, _, _ = load_verified_model(
        "matched_flat_baseline", model_card_path=model_card_path, models_dir=models_dir
    )
    cf_hier_loaded, _, _ = load_verified_model(
        "colorfree_hierarchical", model_card_path=model_card_path, models_dir=models_dir
    )
    print("  Verified SHA-256 reload succeeded for all 3 persisted .joblib models.", flush=True)

    # ------------------------------------------------------------------
    # Step 4: ONE-TIME AUTHORIZED LOCKED TEST EVALUATION (888 images, 221 leaves)
    # ------------------------------------------------------------------
    print("[Stage 4] Step 4: Executing ONE-TIME locked test evaluation (888 images, 221 leaves)...", flush=True)
    test_df = get_locked_test_df(manifest_df, allow_locked_test=True)
    if len(set(train_df["leaf_id"]) & set(test_df["leaf_id"])) != 0:
        raise AssertionError("FATAL: train and locked test share leaf_id!")
    if len(X_test) != len(test_df):
        raise AssertionError("X_test row count mismatch with locked test_df!")

    y_sp_te = test_df["species"].to_numpy(dtype=object)
    y_gen_te = test_df["genus"].to_numpy(dtype=object)
    leaf_te = test_df["leaf_id"].to_numpy(dtype=object)

    # Score all pre-registered models on locked test.
    p_prim_s1 = align_proba_columns(prim_hier_loaded.predict_genus_proba(X_test), prim_hier_loaded.genera_, genera)
    p_prim_or = align_proba_columns(prim_hier_loaded.predict_oracle_species_proba(X_test, y_gen_te), prim_hier_loaded.classes_, classes)
    p_prim_hd = align_proba_columns(prim_hier_loaded.predict_proba(X_test, routing="hard"), prim_hier_loaded.classes_, classes)
    p_prim_sf = align_proba_columns(prim_hier_loaded.predict_proba(X_test, routing="soft"), prim_hier_loaded.classes_, classes)

    p_flat_all = align_proba_columns(matched_flat_loaded.predict_proba(X_test), np.asarray(matched_flat_loaded.classes_, dtype=object), classes)

    p_cf_s1 = align_proba_columns(cf_hier_loaded.predict_genus_proba(X_test), cf_hier_loaded.genera_, genera)
    p_cf_or = align_proba_columns(cf_hier_loaded.predict_oracle_species_proba(X_test, y_gen_te), cf_hier_loaded.classes_, classes)
    p_cf_hd = align_proba_columns(cf_hier_loaded.predict_proba(X_test, routing="hard"), cf_hier_loaded.classes_, classes)
    p_cf_sf = align_proba_columns(cf_hier_loaded.predict_proba(X_test, routing="soft"), cf_hier_loaded.classes_, classes)

    p_cf_flat = align_proba_columns(cf_flat.predict_proba(X_test), np.asarray(cf_flat.classes_, dtype=object), classes)

    p_svm_s1 = align_proba_columns(svm_hier.predict_genus_proba(X_test), svm_hier.genera_, genera)
    p_svm_or = align_proba_columns(svm_hier.predict_oracle_species_proba(X_test, y_gen_te), svm_hier.classes_, classes)
    p_svm_hd = align_proba_columns(svm_hier.predict_proba(X_test, routing="hard"), svm_hier.classes_, classes)
    p_svm_sf = align_proba_columns(svm_hier.predict_proba(X_test, routing="soft"), svm_hier.classes_, classes)

    # Live raw-JPEG end-to-end serving parity verification on 15 locked test images (3 per genus).
    parity_verified_count = 0
    parity_feat_max_abs_diff = float("nan")
    parity_proba_max_abs_diff = float("nan")
    if has_raw_images and "image_abs_path" in test_df.columns:
        probe_indices: list[int] = []
        for g in genera.tolist():
            g_rows = np.flatnonzero(y_gen_te == str(g))[:3]
            probe_indices.extend(g_rows.tolist())
        feat_diffs: list[float] = []
        proba_diffs: list[float] = []
        for r_i in probe_indices:
            img_path = Path(str(test_df.iloc[r_i]["image_abs_path"]))
            vec, _ = extract_leaf_features(img_path.read_bytes())
            feat_diffs.append(float(np.max(np.abs(vec - X_test[r_i]))))
            p_live = align_proba_columns(
                prim_hier_loaded.predict_proba(vec[None, :], routing="soft"),
                prim_hier_loaded.classes_,
                classes,
            )[0]
            proba_diffs.append(float(np.max(np.abs(p_live - p_prim_sf[r_i]))))
        parity_verified_count = len(probe_indices)
        parity_feat_max_abs_diff = float(max(feat_diffs)) if feat_diffs else 0.0
        parity_proba_max_abs_diff = float(max(proba_diffs)) if proba_diffs else 0.0
        if parity_feat_max_abs_diff != 0.0:
            raise AssertionError(
                f"Live raw-JPEG feature extraction parity failed: feat_max_abs_diff={parity_feat_max_abs_diff}"
            )
        if parity_proba_max_abs_diff > 1e-12:
            raise AssertionError(
                f"Live raw-JPEG -> .joblib probability parity failed: proba_max_abs_diff={parity_proba_max_abs_diff}"
            )
        print(
            f"  Live raw-JPEG -> .joblib serving parity verified on {parity_verified_count} test images: "
            f"feature_max_abs_diff={parity_feat_max_abs_diff:.1f}, "
            f"proba_max_abs_diff={parity_proba_max_abs_diff:.2e}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Step 5: Assemble 6 Report Tables & 300 DPI Figures
    # ------------------------------------------------------------------
    def _bench_row(
        key: str,
        arch: str,
        fam: str,
        preset: str,
        n_feat: int,
        p_eval: np.ndarray,
        train_oof_f1: float,
        p_s1: np.ndarray | None = None,
        p_or: np.ndarray | None = None,
        p_hd: np.ndarray | None = None,
    ) -> dict[str, Any]:
        m_img = compute_classification_metrics(y_sp_te, p_eval, classes)
        m_leaf = compute_specimen_level_metrics(y_sp_te, p_eval, classes, leaf_te)
        ece_val, _ = compute_expected_calibration_error(y_sp_te, p_eval, classes)

        s1_f1 = float("nan")
        s1_acc = float("nan")
        or_f1 = float("nan")
        or_top1 = float("nan")
        hd_f1 = float("nan")
        hd_top3 = float("nan")
        if p_s1 is not None:
            ms1 = compute_classification_metrics(y_gen_te, p_s1, genera)
            s1_f1, s1_acc = ms1["macro_f1"], ms1["top1_acc"]
        if p_or is not None:
            mor = compute_classification_metrics(y_sp_te, p_or, classes)
            or_f1, or_top1 = mor["macro_f1"], mor["top1_acc"]
        if p_hd is not None:
            mhd = compute_classification_metrics(y_sp_te, p_hd, classes)
            hd_f1, hd_top3 = mhd["macro_f1"], mhd["top3_acc"]

        return {
            "model_key": key,
            "architecture": arch,
            "model_family": fam,
            "feature_preset": preset,
            "n_features": int(n_feat),
            "n_test_images": int(len(test_df)),
            "n_test_leaves": int(m_leaf["n_leaves"]),
            "stage1_genus_f1": s1_f1,
            "stage1_genus_acc": s1_acc,
            "oracle_species_f1": or_f1,
            "oracle_species_top1": or_top1,
            "hier_hard_f1": hd_f1,
            "hier_hard_top3": hd_top3,
            "test_image_macro_f1": m_img["macro_f1"],
            "test_image_weighted_f1": m_img["weighted_f1"],
            "test_image_top1": m_img["top1_acc"],
            "test_image_top3": m_img["top3_acc"],
            "test_image_log_loss": m_img["log_loss"],
            "test_image_ece": ece_val,
            "test_leaf_macro_f1": float(m_leaf["leaf_macro_f1"]),
            "test_leaf_top1": float(m_leaf["leaf_top1_acc"]),
            "test_leaf_top3": float(m_leaf["leaf_top3_acc"]),
            "train_oof_macro_f1": float(train_oof_f1),
            "generalization_delta_test_minus_oof": float(m_img["macro_f1"] - train_oof_f1),
        }

    bench_df = pd.DataFrame(
        [
            _bench_row(
                "primary_hierarchical_all112",
                "two_stage_hier_soft",
                "soft_vote_classical",
                "all_features",
                112,
                p_prim_sf,
                cv_all.summary["hier_soft_oof_f1"],
                p_s1=p_prim_s1,
                p_or=p_prim_or,
                p_hd=p_prim_hd,
            ),
            _bench_row(
                "matched_flat_all112",
                "flat_33class",
                "soft_vote_classical",
                "all_features",
                112,
                p_flat_all,
                cv_all.summary["flat_oof_f1"],
            ),
            _bench_row(
                "single_svm_rbf_tuned_hier_all112",
                "two_stage_hier_soft",
                "svm_rbf_tuned",
                "all_features",
                112,
                p_svm_sf,
                svm_train_oof_f1,
                p_s1=p_svm_s1,
                p_or=p_svm_or,
                p_hd=p_svm_hd,
            ),
            _bench_row(
                "colorfree_hierarchical_smt96",
                "two_stage_hier_soft",
                "soft_vote_classical",
                "shape_margin_texture",
                96,
                p_cf_sf,
                cv_cf.summary["hier_soft_oof_f1"],
                p_s1=p_cf_s1,
                p_or=p_cf_or,
                p_hd=p_cf_hd,
            ),
            _bench_row(
                "colorfree_flat_smt96",
                "flat_33class",
                "soft_vote_classical",
                "shape_margin_texture",
                96,
                p_cf_flat,
                cv_cf.summary["flat_oof_f1"],
            ),
        ]
    )

    # Cluster-robust locked test significance tests (n=888 images / n=221 independent leaves).
    test_hyps = [
        (
            "T1_hier_soft_vs_matched_flat_all112",
            "Hier-Soft (soft_vote, all112)",
            "Flat-33 (soft_vote, all112)",
            p_prim_sf,
            p_flat_all,
        ),
        (
            "T2_soft_vs_hard_routing_all112",
            "Hier-Soft (soft_vote, all112)",
            "Hier-Hard (soft_vote, all112)",
            p_prim_sf,
            p_prim_hd,
        ),
        (
            "T3_all112_vs_colorfree_smt96_hier",
            "Hier-Soft (soft_vote, all112)",
            "Hier-Soft (soft_vote, smt96)",
            p_prim_sf,
            p_cf_sf,
        ),
        (
            "T4_soft_vote_vs_single_svm_tuned_hier",
            "Hier-Soft (soft_vote, all112)",
            "Hier-Soft (svm_rbf_tuned, all112)",
            p_prim_sf,
            p_svm_sf,
        ),
        (
            "T5_colorfree_hier_soft_vs_flat_smt96",
            "Hier-Soft (soft_vote, smt96)",
            "Flat-33 (soft_vote, smt96)",
            p_cf_sf,
            p_cf_flat,
        ),
    ]
    sig_rows: list[dict[str, Any]] = []
    for hid, lbl_a, lbl_b, pa, pb in test_hyps:
        st = compare_models_statistically(
            y_sp_te, pa, pb, classes, leaf_te, n_bootstrap=n_bootstrap, seed=RANDOM_STATE
        )
        sig_rows.append({"hypothesis_id": hid, "model_a": lbl_a, "model_b": lbl_b, **st})
    sig_df = pd.DataFrame(sig_rows)
    sig_df["p_mcnemar_leaf_holm"] = apply_holm_bonferroni(sig_df["p_mcnemar_leaf"].to_numpy())
    sig_df["p_boot_f1_holm"] = apply_holm_bonferroni(sig_df["p_boot_macro_f1"].to_numpy())

    # Detailed error analysis on Primary Hierarchical Champion.
    per_genus_df = summarize_per_genus_specialists(
        y_sp_te, y_gen_te, classes, genera, p_prim_s1, p_prim_or, p_prim_hd, p_prim_sf, p_flat_all
    )
    per_species_df = build_per_species_test_table(
        test_df, train_df, classes, p_prim_or, p_prim_sf, p_flat_all
    )
    pred_prim_sf = classes[np.argmax(p_prim_sf, axis=1)]
    pred_prim_s1 = genera[np.argmax(p_prim_s1, axis=1)]
    err_decomp_prim = decompose_hierarchical_errors(y_sp_te, y_gen_te, pred_prim_s1, pred_prim_sf, genera)
    top_pairs_df = extract_top_confused_pairs(y_sp_te, pred_prim_sf, top_n=15)

    tau_star = float(tau_info_all["tau_warn"])
    slices_df = summarize_error_slices(test_df, train_df, p_prim_sf, classes, tau_warn=tau_star)
    ece_prim, bins_df = compute_expected_calibration_error(y_sp_te, p_prim_sf, classes, n_bins=10)

    # Update models/model_card.json with final locked-test summary metrics (still 100% portable).
    prim_row = bench_df.loc[bench_df["model_key"] == "primary_hierarchical_all112"].iloc[0]
    flat_row = bench_df.loc[bench_df["model_key"] == "matched_flat_all112"].iloc[0]
    cf_row = bench_df.loc[bench_df["model_key"] == "colorfree_hierarchical_smt96"].iloc[0]
    card["metrics_summary"] = {
        "train_5fold_oof": {
            "primary_hierarchical_macro_f1": round(float(cv_all.summary["hier_soft_oof_f1"]), 6),
            "primary_hierarchical_top1": round(float(cv_all.summary["hier_soft_oof_top1"]), 6),
            "primary_hierarchical_top3": round(float(cv_all.summary["hier_soft_oof_top3"]), 6),
            "primary_hierarchical_ece": round(float(train_oof_ece_all), 6),
            "matched_flat_macro_f1": round(float(cv_all.summary["flat_oof_f1"]), 6),
            "colorfree_hierarchical_macro_f1": round(float(cv_cf.summary["hier_soft_oof_f1"]), 6),
        },
        "locked_test_one_time": {
            "n_test_images": int(len(test_df)),
            "n_test_leaves": int(prim_row["n_test_leaves"]),
            "primary_stage1_genus_f1": round(float(prim_row["stage1_genus_f1"]), 6),
            "primary_stage1_genus_acc": round(float(prim_row["stage1_genus_acc"]), 6),
            "primary_oracle_species_f1": round(float(prim_row["oracle_species_f1"]), 6),
            "primary_hier_hard_f1": round(float(prim_row["hier_hard_f1"]), 6),
            "primary_hier_hard_top3": round(float(prim_row["hier_hard_top3"]), 6),
            "primary_hier_soft_image_macro_f1": round(float(prim_row["test_image_macro_f1"]), 6),
            "primary_hier_soft_image_top1": round(float(prim_row["test_image_top1"]), 6),
            "primary_hier_soft_image_top3": round(float(prim_row["test_image_top3"]), 6),
            "primary_hier_soft_image_logloss": round(float(prim_row["test_image_log_loss"]), 6),
            "primary_hier_soft_image_ece": round(float(ece_prim), 6),
            "primary_hier_soft_leaf_macro_f1": round(float(prim_row["test_leaf_macro_f1"]), 6),
            "primary_hier_soft_leaf_top1": round(float(prim_row["test_leaf_top1"]), 6),
            "primary_hier_soft_leaf_top3": round(float(prim_row["test_leaf_top3"]), 6),
            "primary_type1_genus_errors": int(err_decomp_prim["n_type1_genus_errors"]),
            "primary_type2_sibling_errors": int(err_decomp_prim["n_type2_sibling_errors"]),
            "primary_soft_rescued_images": int(err_decomp_prim["n_soft_rescued"]),
            "matched_flat_image_macro_f1": round(float(flat_row["test_image_macro_f1"]), 6),
            "matched_flat_image_top1": round(float(flat_row["test_image_top1"]), 6),
            "matched_flat_leaf_top1": round(float(flat_row["test_leaf_top1"]), 6),
            "colorfree_hier_soft_image_macro_f1": round(float(cf_row["test_image_macro_f1"]), 6),
            "colorfree_hier_soft_leaf_top1": round(float(cf_row["test_leaf_top1"]), 6),
            "live_jpeg_parity_n_images": int(parity_verified_count),
            "live_jpeg_feature_max_abs_diff": 0.0 if parity_verified_count > 0 else None,
            "live_jpeg_proba_max_abs_diff": float(parity_proba_max_abs_diff) if parity_verified_count > 0 else None,
        },
    }
    validate_model_card(card)
    Path(model_card_path).write_bytes(
        (json.dumps(card, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )

    print(f"[Stage 4] Exporting 6 locked-test tables to: {tables_dir}", flush=True)
    export_report_table(
        bench_df,
        "stage4_locked_test_benchmark",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 One-Time Locked Test Benchmark (888 Images, 221 Physical Leaves) vs. Train 5-Fold OOF",
    )
    export_report_table(
        sig_df,
        "stage4_test_significance_tests",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 Locked Test Cluster-Robust Statistical Significance Tests (n=888 Images, n=221 Independent Leaves)",
    )
    export_report_table(
        per_genus_df,
        "stage4_per_genus_test_breakdown",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 Locked Test Per-Genus Specialist Breakdown & Type-I/Type-II Error Taxonomy",
    )
    export_report_table(
        per_species_df,
        "stage4_per_species_test_metrics",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 Locked Test Per-Species Metrics across All 33 Species",
    )
    export_report_table(
        top_pairs_df,
        "stage4_top_confused_pairs",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 Top Confused Species Pairs on Locked Test Set (Primary Hierarchical Champion)",
    )
    export_report_table(
        slices_df,
        "stage4_error_slice_diagnostics",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-4 Locked Test Error Slices by Tree Visibility, Lighting Mode, and Train-Derived Confidence Threshold",
    )

    print(f"[Stage 4] Rendering 300 DPI figures to: {figures_dir}", flush=True)
    _plot_locked_test_comparison(bench_df, per_genus_df, figures_dir=figures_dir)
    _plot_species_confusion_matrix(y_sp_te, pred_prim_sf, classes, genera, figures_dir=figures_dir)

    hi_slice = slices_df[slices_df["slice_name"].str.startswith("high_conf")].iloc[0]
    lo_rows = slices_df[slices_df["slice_name"].str.startswith("low_conf")]
    lo_acc_val = float(lo_rows.iloc[0]["top1_acc"]) if not lo_rows.empty else 0.0
    _plot_error_and_calibration(
        per_species_df=per_species_df,
        bins_df=bins_df,
        ece=ece_prim,
        tau_warn=tau_star,
        hi_acc=float(hi_slice["top1_acc"]),
        lo_acc=lo_acc_val,
        hi_cov=float(hi_slice["image_share"]),
        figures_dir=figures_dir,
    )

    print(
        f"\n[Stage 4 DONE in {time.perf_counter() - t0_all:.1f}s]\n"
        f"  Primary Hier-Soft (112) Locked Test: "
        f"Stage-1 Genus F1={prim_row['stage1_genus_f1']:.4f} ({prim_row['stage1_genus_acc']*100:.2f}%) | "
        f"Oracle F1={prim_row['oracle_species_f1']:.4f} | "
        f"Image F1={prim_row['test_image_macro_f1']:.4f} (Top1={prim_row['test_image_top1']*100:.2f}%, Top3={prim_row['test_image_top3']*100:.2f}%) | "
        f"Leaf(221) F1={prim_row['test_leaf_macro_f1']:.4f} (Top1={prim_row['test_leaf_top1']*100:.2f}%)\n"
        f"  Matched Flat-33   (112) Locked Test: "
        f"Image F1={flat_row['test_image_macro_f1']:.4f} (Top1={flat_row['test_image_top1']*100:.2f}%, Top3={flat_row['test_image_top3']*100:.2f}%) | "
        f"Leaf(221) Top1={flat_row['test_leaf_top1']*100:.2f}%\n"
        f"  Color-Free Hier   (96)  Locked Test: "
        f"Image F1={cf_row['test_image_macro_f1']:.4f} (Top1={cf_row['test_image_top1']*100:.2f}%, Top3={cf_row['test_image_top3']*100:.2f}%) | "
        f"Leaf(221) Top1={cf_row['test_leaf_top1']*100:.2f}%\n"
        f"  Errors (Primary Soft): Total={err_decomp_prim['n_total_errors']}/{len(test_df)} "
        f"(Type-I Cross-Genus={err_decomp_prim['n_type1_genus_errors']}, "
        f"Type-II Sibling={err_decomp_prim['n_type2_sibling_errors']}, Soft-Rescued={err_decomp_prim['n_soft_rescued']})",
        flush=True,
    )
    return {
        "benchmark": bench_df,
        "significance": sig_df,
        "per_genus": per_genus_df,
        "per_species": per_species_df,
        "top_pairs": top_pairs_df,
        "error_slices": slices_df,
        "model_card": card,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-4 Frozen Final Training, SHA-256 Model Card Generation, & One-Time Locked Test Evaluation."
    )
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--features", type=Path, default=FEATURES_CACHE_PATH)
    parser.add_argument("--leafsnap-root", type=Path, default=DEFAULT_LEAFSNAP_ROOT)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--model-card", type=Path, default=MODEL_CARD_PATH)
    parser.add_argument("--tables-dir", type=Path, default=REPORTS_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=REPORTS_FIGURES_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--latex", action="store_true", help="Also export LaTeX (.tex) tables.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing model_card.json if present.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_stage4_final_evaluation(
        manifest_path=args.manifest,
        features_path=args.features,
        leafsnap_root=args.leafsnap_root,
        models_dir=args.models_dir,
        model_card_path=args.model_card,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        n_jobs=args.n_jobs,
        n_bootstrap=args.n_bootstrap,
        export_latex=args.latex,
        overwrite=args.overwrite,
    )
