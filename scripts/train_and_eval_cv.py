"""Stage-3 CLI: Train-Only CV Benchmark (Flat Baseline vs. 2-Stage Hierarchical Models).

Strictly operates on ``get_train_df(manifest_df)`` (3,539 images, 883 physical leaves).
Locked test rows are discarded immediately after manifest SHA-256 verification and are
NEVER accessed during CV, ablation, sensitivity analysis, or significance testing.

Outputs:
  - Report tables (CSV + Markdown + optional LaTeX ``--latex``):
      * reports/tables/stage3_cv_main_benchmark.{csv,md,tex}
      * reports/tables/stage3_feature_ablation.{csv,md,tex}
      * reports/tables/stage3_crosstree_sensitivity.{csv,md,tex}
      * reports/tables/stage3_significance_tests.{csv,md,tex}
      * reports/tables/stage3_genus_specialist_breakdown.{csv,md,tex}
  - Report figures (300 DPI PNG):
      * reports/figures/stage3_flat_vs_hierarchical_cv.png
      * reports/figures/stage3_ablation_and_crosstree.png
      * reports/figures/stage3_hierarchical_error_decomposition.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    FEATURES_CACHE_PATH,
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
    REPORTS_TABLES_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.data.splits import (  # noqa: E402
    compute_manifest_sha256,
    get_train_df,
    iter_cross_tree_cv_splits,
    iter_leaf_cv_splits,
    load_split_manifest,
)
from src.evaluation.metrics import (  # noqa: E402
    PairedCVResult,
    apply_holm_bonferroni,
    compare_models_statistically,
    run_paired_cv_experiment,
)
from src.evaluation.reporting import export_report_table, save_report_figure  # noqa: E402
from src.features.extractors import (  # noqa: E402
    load_feature_cache,
    select_feature_indices,
)
from src.models import (  # noqa: E402
    CORE_MODEL_FAMILIES,
    TUNED_MODEL_FAMILIES,
    HierarchicalLeafClassifier,
    build_classical_estimator,
)

PRIMARY_PRESETS: tuple[str, ...] = ("shape_margin_texture", "all_features")
ALL_ABLATION_PRESETS: tuple[str, ...] = (
    "shape_only",
    "shape_margin",
    "shape_margin_texture",
    "color_only",
    "all_features",
)
ABLATION_FAMILIES: tuple[str, ...] = ("logreg", "svm_rbf", "lightgbm")

FAMILY_DISPLAY: dict[str, str] = {
    "logreg": "LogReg",
    "lda": "Shrink-LDA",
    "svm_rbf": "RBF-SVM",
    "random_forest": "RandForest",
    "extra_trees": "ExtraTrees",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "soft_vote_classical": "SoftVote",
    "logreg_tuned": "LogReg*",
    "svm_rbf_tuned": "RBF-SVM*",
    "hybrid_svm_to_logreg": "Hybrid(S->L)",
}


def _load_train_only_dataset(
    manifest_path: Path,
    features_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Load and SHA-256-verify train partition ONLY; drop test rows immediately."""
    manifest_df = load_split_manifest(manifest_path, verify_files=False)
    manifest_sha = compute_manifest_sha256(manifest_path)
    cache = load_feature_cache(features_path, expected_manifest_sha256=manifest_sha)

    manifest_fids = manifest_df["file_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(cache["file_ids"], manifest_fids):
        raise ValueError(
            "Feature cache file_id ordering does not match split_manifest.csv! "
            "Re-run scripts/extract_features.py."
        )

    train_mask = manifest_df["split"].to_numpy() == "train"
    train_df = get_train_df(manifest_df)
    X_train = np.ascontiguousarray(cache["X"][train_mask], dtype=np.float64)
    if len(X_train) != len(train_df):
        raise AssertionError("Train feature matrix row count mismatch.")

    # Explicitly discard full cache reference so locked test rows are not retained.
    del cache
    return train_df, X_train, manifest_sha


def _build_pair(
    family: str,
    preset: str,
    seed: int,
    n_jobs: int,
) -> tuple[Any, HierarchicalLeafClassifier]:
    """Instantiate paired Flat and 2-Stage Hierarchical estimators for a family."""
    if family == "hybrid_svm_to_logreg":
        flat_est = build_classical_estimator("svm_rbf", feature_preset=preset, seed=seed, n_jobs=n_jobs)
        s1_est = build_classical_estimator("svm_rbf", feature_preset=preset, seed=seed, n_jobs=n_jobs)
        s2_est = build_classical_estimator("logreg", feature_preset=preset, seed=seed, n_jobs=n_jobs)
        return flat_est, HierarchicalLeafClassifier(s1_est, s2_est, routing="soft")

    flat_est = build_classical_estimator(family, feature_preset=preset, seed=seed, n_jobs=n_jobs)
    s1_est = build_classical_estimator(family, feature_preset=preset, seed=seed, n_jobs=n_jobs)
    s2_est = build_classical_estimator(family, feature_preset=preset, seed=seed, n_jobs=n_jobs)
    return flat_est, HierarchicalLeafClassifier(s1_est, s2_est, routing="soft")


def _plot_flat_vs_hierarchical(
    main_df: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Plot 2-panel comparison of Flat vs. Hierarchical (Hard/Soft) + Stage-2 Oracle ceiling."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), sharey=True)

    # Single canonical row ordering across both panels so shared y-axis labels match 100%.
    canonical_order = (
        main_df[main_df["feature_preset"] == "all_features"]
        .sort_values("hier_soft_oof_f1", ascending=True)["model_family"]
        .tolist()
    )

    panel_specs = [
        ("shape_margin_texture", "A. Color-Free Backbone: Shape + Margin + Texture (96 Features)"),
        ("all_features", "B. Full Mask-Isolated Set: All Features (112 Features)"),
    ]

    for ax, (preset, title) in zip(axes, panel_specs):
        sub = (
            main_df[main_df["feature_preset"] == preset]
            .set_index("model_family")
            .loc[canonical_order]
            .reset_index()
        )
        y = np.arange(len(sub))
        h = 0.25

        ax.barh(y - h, sub["flat_oof_f1"], height=h, label="Flat 33-Class Baseline", color="#8d99ae")
        ax.barh(y, sub["hier_hard_oof_f1"], height=h, label="2-Stage Hierarchical (Hard)", color="#457b9d")
        ax.barh(y + h, sub["hier_soft_oof_f1"], height=h, label="2-Stage Hierarchical (Soft)", color="#2a9d8f")
        ax.scatter(
            sub["oracle_oof_f1"],
            y + h,
            marker="D",
            s=36,
            color="#e76f51",
            zorder=5,
            label="Stage-2 Oracle Ceiling",
        )

        for yi, row in sub.iterrows():
            # Place Soft F1 neatly inside the teal bar so it never collides with the Oracle diamond.
            val = float(row["hier_soft_oof_f1"])
            ax.text(
                val - 0.004,
                yi + h,
                f"{val:.3f}",
                va="center",
                ha="right",
                fontsize=7.6,
                color="white",
                fontweight="bold",
            )

        labels = [FAMILY_DISPLAY.get(str(f), str(f)) for f in sub["model_family"]]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.set_xlim(0.75, 1.005)
        ax.set_xlabel("Pooled 5-Fold leaf_id OOF Species Macro-F1 (Train Partition Only)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=4,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "Stage-3 Train CV Benchmark: Flat 33-Class Baseline vs. 2-Stage Hierarchical Models (* = Nested Inner-CV Tuned)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage3_flat_vs_hierarchical_cv.png", figures_dir=figures_dir)


def _plot_ablation_and_crosstree(
    ablation_df: pd.DataFrame,
    crosstree_df: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Plot 2-panel progressive feature ablation & leaf_id vs. cross-tree sensitivity."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 6.6), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel A: 5-Preset ablation for top kernel/linear/GBDT representatives (Hierarchical Soft).
    preset_order = list(ALL_ABLATION_PRESETS)
    preset_labels = ["Shape\n(26)", "Shape+\nMargin\n(70)", "Shape+Margin\n+Texture\n(96)", "Color\nOnly\n(16)", "All\nFeatures\n(112)"]
    x = np.arange(len(preset_order))

    style_map = {
        ("svm_rbf", "leaf_id_5fold"): ("#1d3557", "-", "o", "RBF-SVM (leaf_id 5-Fold)"),
        ("logreg", "leaf_id_5fold"): ("#2a9d8f", "-", "s", "LogReg (leaf_id 5-Fold)"),
        ("lightgbm", "leaf_id_5fold"): ("#d97706", "-", "^", "LightGBM (leaf_id 5-Fold)"),
        ("svm_rbf", "tree_id_2fold_crosstree"): ("#1d3557", "--", "o", "RBF-SVM (Cross-Tree 2-Fold)"),
        ("logreg", "tree_id_2fold_crosstree"): ("#2a9d8f", "--", "s", "LogReg (Cross-Tree 2-Fold)"),
        ("lightgbm", "tree_id_2fold_crosstree"): ("#e76f51", "--", "^", "LightGBM (Cross-Tree 2-Fold)"),
    }
    for (fam, cv_name), (col, ls, mk, lbl) in style_map.items():
        sub = ablation_df[(ablation_df["model_family"] == fam) & (ablation_df["cv_grouping"] == cv_name)]
        if sub.empty:
            continue
        vals = [
            float(sub.loc[sub["feature_preset"] == p, "hier_soft_oof_f1"].iloc[0])
            for p in preset_order
        ]
        ax1.plot(x, vals, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(preset_labels, fontsize=8.8)
    ax1.set_ylim(0.22, 1.01)
    ax1.set_ylabel("2-Stage Hierarchical (Soft) OOF Species Macro-F1")
    ax1.set_title("A. 5-Group Feature Ablation (leaf_id CV vs. Cross-Tree CV)", fontweight="bold")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        fontsize=8.0,
    )

    # Panel B: Cross-Tree generalization across classical families (96 vs 112 features).
    ct_all = (
        crosstree_df[crosstree_df["feature_preset"] == "all_features"]
        .sort_values("tree_hier_soft_oof_f1", ascending=False)
        .reset_index(drop=True)
    )
    fams = ct_all["model_family"].tolist()
    ct_smt = crosstree_df[crosstree_df["feature_preset"] == "shape_margin_texture"].set_index("model_family")

    xb = np.arange(len(fams))
    w = 0.26
    vals_leaf_all = ct_all["leaf_hier_soft_oof_f1"].to_numpy(dtype=np.float64)
    vals_tree_all = ct_all["tree_hier_soft_oof_f1"].to_numpy(dtype=np.float64)
    vals_tree_smt = np.asarray(
        [float(ct_smt.loc[f, "tree_hier_soft_oof_f1"]) for f in fams], dtype=np.float64
    )

    ax2.bar(xb - w, vals_leaf_all, width=w, color="#457b9d", label="leaf_id 5-Fold (All 112)")
    ax2.bar(xb, vals_tree_all, width=w, color="#2a9d8f", label="Cross-Tree 2-Fold (All 112)")
    ax2.bar(xb + w, vals_tree_smt, width=w, color="#e76f51", label="Cross-Tree 2-Fold (Color-Free 96)")

    for i, (va, vs) in enumerate(zip(vals_tree_all, vals_tree_smt)):
        ax2.text(i, va + 0.008, f"{va:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax2.text(i + w, vs + 0.008, f"{vs:.2f}", ha="center", va="bottom", fontsize=7.0, color="#9e2a2b")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([FAMILY_DISPLAY.get(f, f) for f in fams], rotation=28, ha="right", fontsize=8.4)
    ax2.set_ylim(0.55, 1.02)
    ax2.set_ylabel("Hierarchical Soft OOF Species Macro-F1")
    ax2.set_title("B. Cross-Tree (32 Multi-Tree Species) Sensitivity & Color Impact", fontweight="bold")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        frameon=True,
        fontsize=8.0,
    )

    fig.suptitle(
        "Stage-3 Feature Group Ablation & Unseen-Tree (tree_id) Generalization Sensitivity (Train Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage3_ablation_and_crosstree.png", figures_dir=figures_dir)


def _plot_error_decomposition(
    best_res: PairedCVResult,
    figures_dir: Path,
) -> Path:
    """Plot Stage-1 5x5 OOF Genus Confusion Matrix + Per-Genus Type-I vs Type-II error breakdown."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    # Panel A: Normalized Stage-1 5x5 Genus Confusion Matrix with raw counts.
    cm = best_res.stage1_confusion_matrix
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm_norm[r, c] * 100:.1f}%\n({cm[r, c]})"

    genera_labels = [str(g) for g in best_res.genera.tolist()]
    sns.heatmap(
        cm_norm * 100.0,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        xticklabels=genera_labels,
        yticklabels=genera_labels,
        cbar_kws={"label": "Row Recall (%)"},
        ax=ax1,
    )
    ax1.set_xlabel("Predicted Stage-1 Genus")
    ax1.set_ylabel("True Genus")
    ax1.set_title(
        f"A. Stage-1 OOF Genus Confusion ({FAMILY_DISPLAY.get(best_res.model_family, best_res.model_family)}, {best_res.feature_preset})\n"
        f"Genus Macro-F1 = {best_res.summary['stage1_genus_oof_f1']:.4f} | Acc = {best_res.summary['stage1_genus_oof_acc'] * 100:.2f}%",
        fontweight="bold",
        fontsize=9.8,
    )

    # Panel B: Per-genus Macro-F1 (Oracle vs Soft vs Flat) + stacked Type-I/Type-II error counts.
    pg = best_res.per_genus_df.copy()
    x = np.arange(len(pg))
    w = 0.25

    ax2.bar(x - w, pg["oracle_species_macro_f1"], width=w, color="#e76f51", label="Stage-2 Oracle F1")
    ax2.bar(x, pg["hier_soft_macro_f1"], width=w, color="#2a9d8f", label="2-Stage Soft E2E F1")
    ax2.bar(x + w, pg["flat_macro_f1"], width=w, color="#8d99ae", label="Flat 33-Class F1")

    for i, row in pg.iterrows():
        t1 = int(row["soft_type1_genus_err"])
        t2 = int(row["soft_type2_sibling_err"])
        ax2.text(
            i,
            max(float(row["oracle_species_macro_f1"]), float(row["hier_soft_macro_f1"]), float(row["flat_macro_f1"])) + 0.012,
            f"Err: T1={t1} / T2={t2}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1d3557",
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"{r['genus']}\n({int(r['n_species'])} sp, n={int(r['n_samples'])})" for _, r in pg.iterrows()],
        fontsize=8.8,
    )
    ax2.set_ylim(0.75, 1.05)
    ax2.set_ylabel("Per-Genus Species Macro-F1 (Global-FP Aware)")
    ax2.set_title(
        "B. Per-Genus Specialist F1 & Error Taxonomy (T1=Cross-Genus, T2=Intra-Genus Sibling)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=True,
        fontsize=8.6,
    )

    fig.suptitle(
        "Stage-3 Hierarchical Error Propagation & Per-Genus Specialist Diagnostics (Train OOF Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(
        fig, "stage3_hierarchical_error_decomposition.png", figures_dir=figures_dir
    )


def run_stage3_cv(
    manifest_path: Path = SPLIT_MANIFEST_PATH,
    features_path: Path = FEATURES_CACHE_PATH,
    tables_dir: Path = REPORTS_TABLES_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    n_jobs: int = -1,
    n_bootstrap: int = 5000,
    export_latex: bool = False,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute full Phase-3 train-only CV benchmark, ablation, cross-tree, and significance suites."""
    t_all = time.perf_counter()
    print(f"[Stage 3] Loading locked train partition ONLY from {manifest_path} & {features_path}")
    train_df, X_train, manifest_sha = _load_train_only_dataset(manifest_path, features_path)
    leaf_splits = list(iter_leaf_cv_splits(train_df))
    tree_splits = list(iter_cross_tree_cv_splits(train_df))
    print(
        f"[Stage 3] Train quarantined: {len(train_df):,} images, "
        f"{train_df['leaf_id'].nunique()} physical leaves, "
        f"{train_df['species'].nunique()} species | manifest_sha={manifest_sha[:12]}..."
    )

    main_families: tuple[str, ...] = (
        *CORE_MODEL_FAMILIES,
        *TUNED_MODEL_FAMILIES,
        "hybrid_svm_to_logreg",
    )

    # Cache every run keyed by (cv_name, preset, family) to eliminate duplicate computation.
    results_store: dict[tuple[str, str, str], PairedCVResult] = {}

    def _run_or_get(cv_name: str, splits: list[tuple[int, np.ndarray, np.ndarray]], preset: str, family: str) -> PairedCVResult:
        key = (cv_name, preset, family)
        if key in results_store:
            return results_store[key]
        n_feat = int(len(select_feature_indices(preset)))
        flat_est, hier_est = _build_pair(family, preset, seed=seed, n_jobs=n_jobs)
        res = run_paired_cv_experiment(
            X_train=X_train,
            train_df=train_df,
            splits=splits,
            flat_estimator=flat_est,
            hier_estimator=hier_est,
            experiment_name=f"{cv_name}__{preset}__{family}",
            cv_name=cv_name,
            model_family=family,
            feature_preset=preset,
            n_features=n_feat,
            inner_group_col="leaf_id",
        )
        results_store[key] = res
        return res

    # ------------------------------------------------------------------
    # Suite A: Main Model Family x Architecture Benchmark (leaf_id 5-fold)
    # ------------------------------------------------------------------
    print("\n[Stage 3 / Suite A] Running 5-fold leaf_id CV across 11 classical candidates x 2 presets...")
    main_rows: list[dict[str, Any]] = []
    for preset in PRIMARY_PRESETS:
        for family in main_families:
            res = _run_or_get("leaf_id_5fold", leaf_splits, preset, family)
            s = res.summary
            main_rows.append(s)
            print(
                f"  [{preset:20s} | {family:20s}] "
                f"S1-Gen={s['stage1_genus_oof_f1']:.4f} | "
                f"Oracle={s['oracle_oof_f1']:.4f} | "
                f"Hier-Hard={s['hier_hard_oof_f1']:.4f} | "
                f"Hier-Soft={s['hier_soft_oof_f1']:.4f} (Top3={s['hier_soft_oof_top3']:.4f}) | "
                f"Flat={s['flat_oof_f1']:.4f} | "
                f"d(Soft-Flat)={s['delta_soft_minus_flat_oof_f1']:+.4f}",
                flush=True,
            )
    main_df = pd.DataFrame(main_rows)

    # ------------------------------------------------------------------
    # Suite B: Full 5-Preset Feature Group Ablation (leaf_id & cross-tree)
    # ------------------------------------------------------------------
    print("\n[Stage 3 / Suite B] Running 5-preset feature ablation (leaf_id 5-fold + cross-tree 2-fold)...")
    ablation_rows: list[dict[str, Any]] = []
    for cv_name, splits in (("leaf_id_5fold", leaf_splits), ("tree_id_2fold_crosstree", tree_splits)):
        for family in ABLATION_FAMILIES:
            for preset in ALL_ABLATION_PRESETS:
                res = _run_or_get(cv_name, splits, preset, family)
                s = res.summary
                ablation_rows.append(
                    {
                        "cv_grouping": cv_name,
                        "model_family": family,
                        "feature_preset": preset,
                        "n_features": s["n_features"],
                        "n_species": s["n_species"],
                        "stage1_genus_oof_f1": s["stage1_genus_oof_f1"],
                        "oracle_oof_f1": s["oracle_oof_f1"],
                        "hier_hard_oof_f1": s["hier_hard_oof_f1"],
                        "hier_soft_oof_f1": s["hier_soft_oof_f1"],
                        "hier_soft_oof_top1": s["hier_soft_oof_top1"],
                        "hier_soft_oof_top3": s["hier_soft_oof_top3"],
                        "flat_oof_f1": s["flat_oof_f1"],
                        "delta_soft_minus_flat_f1": s["delta_soft_minus_flat_oof_f1"],
                    }
                )
    ablation_df = pd.DataFrame(ablation_rows)

    # ------------------------------------------------------------------
    # Suite C: Cross-Tree (tree_id 2-fold, 32 multi-tree species) Sensitivity
    # ------------------------------------------------------------------
    print("\n[Stage 3 / Suite C] Running 2-fold Cross-Tree (tree_id) sensitivity across all classical candidates...")
    ct_rows: list[dict[str, Any]] = []
    for preset in PRIMARY_PRESETS:
        for family in main_families:
            res_ct = _run_or_get("tree_id_2fold_crosstree", tree_splits, preset, family)
            res_lf = results_store[("leaf_id_5fold", preset, family)]
            sc = res_ct.summary
            sl = res_lf.summary
            ct_rows.append(
                {
                    "feature_preset": preset,
                    "n_features": sc["n_features"],
                    "model_family": family,
                    "n_eval_images_tree": sc["n_eval_images"],
                    "n_species_tree": sc["n_species"],
                    "tree_stage1_genus_oof_f1": sc["stage1_genus_oof_f1"],
                    "tree_oracle_oof_f1": sc["oracle_oof_f1"],
                    "tree_hier_hard_oof_f1": sc["hier_hard_oof_f1"],
                    "tree_hier_soft_oof_f1": sc["hier_soft_oof_f1"],
                    "tree_hier_soft_oof_top1": sc["hier_soft_oof_top1"],
                    "tree_hier_soft_oof_top3": sc["hier_soft_oof_top3"],
                    "tree_flat_oof_f1": sc["flat_oof_f1"],
                    "tree_flat_oof_top1": sc["flat_oof_top1"],
                    "tree_delta_soft_minus_flat_f1": sc["delta_soft_minus_flat_oof_f1"],
                    "leaf_hier_soft_oof_f1": sl["hier_soft_oof_f1"],
                    "leaf_flat_oof_f1": sl["flat_oof_f1"],
                    "leaf_to_tree_drop_soft_f1": float(sl["hier_soft_oof_f1"] - sc["hier_soft_oof_f1"]),
                    "leaf_to_tree_drop_flat_f1": float(sl["flat_oof_f1"] - sc["flat_oof_f1"]),
                }
            )
            print(
                f"  [Cross-Tree | {preset:20s} | {family:20s}] "
                f"S1-Gen={sc['stage1_genus_oof_f1']:.4f} | "
                f"Hier-Soft={sc['hier_soft_oof_f1']:.4f} | "
                f"Flat={sc['flat_oof_f1']:.4f} | "
                f"Drop={sl['hier_soft_oof_f1'] - sc['hier_soft_oof_f1']:+.4f}",
                flush=True,
            )
    crosstree_df = pd.DataFrame(ct_rows)

    # ------------------------------------------------------------------
    # Suite D: Planned Cluster-Robust Statistical Significance Tests
    # ------------------------------------------------------------------
    print("\n[Stage 3 / Suite D] Running cluster-robust McNemar + 5,000 leaf_id block-bootstrap tests...")
    sub_all = main_df[main_df["feature_preset"] == "all_features"]
    sub_smt = main_df[main_df["feature_preset"] == "shape_margin_texture"]

    best_hier_all_fam = str(sub_all.sort_values("hier_soft_oof_f1", ascending=False).iloc[0]["model_family"])
    best_flat_all_fam = str(sub_all.sort_values("flat_oof_f1", ascending=False).iloc[0]["model_family"])
    best_hier_smt_fam = str(sub_smt.sort_values("hier_soft_oof_f1", ascending=False).iloc[0]["model_family"])
    best_single_all_fam = str(
        sub_all[sub_all["model_family"] != "soft_vote_classical"]
        .sort_values("hier_soft_oof_f1", ascending=False)
        .iloc[0]["model_family"]
    )

    res_best_all = results_store[("leaf_id_5fold", "all_features", best_hier_all_fam)]
    res_best_flat_all = results_store[("leaf_id_5fold", "all_features", best_flat_all_fam)]
    res_best_smt = results_store[("leaf_id_5fold", "shape_margin_texture", best_hier_smt_fam)]
    res_best_single_all = results_store[("leaf_id_5fold", "all_features", best_single_all_fam)]
    res_same_fam_smt = results_store[("leaf_id_5fold", "shape_margin_texture", best_hier_all_fam)]
    res_ct_best_all = results_store[("tree_id_2fold_crosstree", "all_features", best_hier_all_fam)]
    res_ct_best_smt = results_store[("tree_id_2fold_crosstree", "shape_margin_texture", best_hier_all_fam)]
    res_lgb_all = results_store[("leaf_id_5fold", "all_features", "lightgbm")]
    res_rf_all = results_store[("leaf_id_5fold", "all_features", "random_forest")]

    y_sp_leaf = train_df.iloc[res_best_all.eval_pos]["species"].to_numpy(dtype=object)
    lids_leaf = train_df.iloc[res_best_all.eval_pos]["leaf_id"].to_numpy(dtype=object)
    y_sp_tree = train_df.iloc[res_ct_best_all.eval_pos]["species"].to_numpy(dtype=object)
    lids_tree = train_df.iloc[res_ct_best_all.eval_pos]["leaf_id"].to_numpy(dtype=object)

    planned_tests: list[tuple[str, str, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "H1a_hier_soft_vs_matched_flat_all112",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Flat-33 ({best_hier_all_fam}, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_best_all.oof_flat_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H1b_hier_soft_vs_matched_flat_smt96",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_smt_fam}, smt96)",
            f"Flat-33 ({best_hier_smt_fam}, smt96)",
            y_sp_leaf,
            res_best_smt.oof_hier_soft_proba,
            res_best_smt.oof_flat_proba,
            res_best_smt.classes,
            lids_leaf,
        ),
        (
            "H1c_best_hier_soft_vs_best_flat_all112",
            "leaf_id_5fold",
            f"Best Hier-Soft ({best_hier_all_fam}, all112)",
            f"Best Flat-33 ({best_flat_all_fam}, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_best_flat_all.oof_flat_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H2a_soft_vs_hard_routing_all112",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Hier-Hard ({best_hier_all_fam}, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_best_all.oof_hier_hard_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H2b_soft_vs_hard_routing_smt96",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_smt_fam}, smt96)",
            f"Hier-Hard ({best_hier_smt_fam}, smt96)",
            y_sp_leaf,
            res_best_smt.oof_hier_soft_proba,
            res_best_smt.oof_hier_hard_proba,
            res_best_smt.classes,
            lids_leaf,
        ),
        (
            "H3a_all112_vs_colorfree_smt96_leaf_cv",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Hier-Soft ({best_hier_all_fam}, smt96)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_same_fam_smt.oof_hier_soft_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H3b_all112_vs_colorfree_smt96_crosstree",
            "tree_id_2fold_crosstree",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Hier-Soft ({best_hier_all_fam}, smt96)",
            y_sp_tree,
            res_ct_best_all.oof_hier_soft_proba,
            res_ct_best_smt.oof_hier_soft_proba,
            res_ct_best_all.classes,
            lids_tree,
        ),
        (
            "H4a_crosstree_hier_soft_vs_flat_all112",
            "tree_id_2fold_crosstree",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Flat-32 ({best_hier_all_fam}, all112)",
            y_sp_tree,
            res_ct_best_all.oof_hier_soft_proba,
            res_ct_best_all.oof_flat_proba,
            res_ct_best_all.classes,
            lids_tree,
        ),
        (
            "H4b_crosstree_hier_soft_vs_flat_smt96",
            "tree_id_2fold_crosstree",
            f"Hier-Soft ({best_hier_all_fam}, smt96)",
            f"Flat-32 ({best_hier_all_fam}, smt96)",
            y_sp_tree,
            res_ct_best_smt.oof_hier_soft_proba,
            res_ct_best_smt.oof_flat_proba,
            res_ct_best_smt.classes,
            lids_tree,
        ),
        (
            "H5a_best_hier_vs_best_single_family",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            f"Hier-Soft ({best_single_all_fam}, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_best_single_all.oof_hier_soft_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H5b_best_hier_vs_lightgbm_hier",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            "Hier-Soft (lightgbm, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_lgb_all.oof_hier_soft_proba,
            res_best_all.classes,
            lids_leaf,
        ),
        (
            "H5c_best_hier_vs_random_forest_hier",
            "leaf_id_5fold",
            f"Hier-Soft ({best_hier_all_fam}, all112)",
            "Hier-Soft (random_forest, all112)",
            y_sp_leaf,
            res_best_all.oof_hier_soft_proba,
            res_rf_all.oof_hier_soft_proba,
            res_best_all.classes,
            lids_leaf,
        ),
    ]

    sig_rows: list[dict[str, Any]] = []
    for hyp_id, cv_lbl, label_a, label_b, yt, pa, pb, cls_arr, lids_arr in planned_tests:
        stat = compare_models_statistically(
            yt, pa, pb, cls_arr, lids_arr, n_bootstrap=n_bootstrap, seed=seed
        )
        sig_rows.append(
            {
                "hypothesis_id": hyp_id,
                "cv_grouping": cv_lbl,
                "model_a": label_a,
                "model_b": label_b,
                **stat,
            }
        )
    sig_df = pd.DataFrame(sig_rows)
    sig_df["p_mcnemar_leaf_holm"] = apply_holm_bonferroni(sig_df["p_mcnemar_leaf"].to_numpy())
    sig_df["p_boot_f1_holm"] = apply_holm_bonferroni(sig_df["p_boot_macro_f1"].to_numpy())

    # Combine per-genus specialist breakdown for both best all_features and best color-free model.
    pg_all = res_best_all.per_genus_df.copy()
    pg_all.insert(0, "feature_preset", "all_features")
    pg_all.insert(0, "model_family", best_hier_all_fam)

    pg_smt = res_best_smt.per_genus_df.copy()
    pg_smt.insert(0, "feature_preset", "shape_margin_texture")
    pg_smt.insert(0, "model_family", best_hier_smt_fam)
    genus_breakdown_df = pd.concat([pg_all, pg_smt], ignore_index=True)

    # ------------------------------------------------------------------
    # Export Tables & Figures
    # ------------------------------------------------------------------
    print(f"\n[Stage 3] Exporting report tables to: {tables_dir}")
    export_report_table(
        main_df,
        "stage3_cv_main_benchmark",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-3 Train-Only 5-Fold leaf_id CV Benchmark: Flat 33-Class Baseline vs. 2-Stage Hierarchical Models",
    )
    export_report_table(
        ablation_df,
        "stage3_feature_ablation",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-3 5-Group Feature Ablation (Flat vs. 2-Stage Hierarchical on leaf_id and Cross-Tree CV)",
    )
    export_report_table(
        crosstree_df,
        "stage3_crosstree_sensitivity",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-3 Cross-Tree (tree_id 2-Fold, 32 Multi-Tree Species) Sensitivity & Generalization Drop",
    )
    export_report_table(
        sig_df,
        "stage3_significance_tests",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-3 Cluster-Robust Statistical Significance Tests (Image/Leaf Exact McNemar & 5,000 leaf_id Block Bootstrap)",
    )
    export_report_table(
        genus_breakdown_df,
        "stage3_genus_specialist_breakdown",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-3 Per-Genus Specialist Breakdown & Type-I/Type-II Error Taxonomy (Train OOF)",
    )

    print(f"[Stage 3] Rendering 300 DPI figures to: {figures_dir}")
    _plot_flat_vs_hierarchical(main_df, figures_dir=figures_dir)
    _plot_ablation_and_crosstree(ablation_df, crosstree_df, figures_dir=figures_dir)
    _plot_error_decomposition(res_best_all, figures_dir=figures_dir)

    wall_s = time.perf_counter() - t_all
    print(
        f"\n[Stage 3 DONE in {wall_s:.1f}s]\n"
        f"  Best All-112 Hier-Soft : {best_hier_all_fam} "
        f"(OOF F1={res_best_all.summary['hier_soft_oof_f1']:.4f}, "
        f"Top1={res_best_all.summary['hier_soft_oof_top1']:.4f}, "
        f"Top3={res_best_all.summary['hier_soft_oof_top3']:.4f} | "
        f"Flat={res_best_all.summary['flat_oof_f1']:.4f})\n"
        f"  Best Color-Free SMT-96 : {best_hier_smt_fam} "
        f"(OOF F1={res_best_smt.summary['hier_soft_oof_f1']:.4f}, "
        f"Top1={res_best_smt.summary['hier_soft_oof_top1']:.4f}, "
        f"Top3={res_best_smt.summary['hier_soft_oof_top3']:.4f} | "
        f"Flat={res_best_smt.summary['flat_oof_f1']:.4f})"
    )

    return {
        "main_benchmark": main_df,
        "feature_ablation": ablation_df,
        "crosstree_sensitivity": crosstree_df,
        "significance_tests": sig_df,
        "genus_breakdown": genus_breakdown_df,
        "best_all_family": best_hier_all_fam,
        "best_smt_family": best_hier_smt_fam,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase-3 Train-Only CV Benchmark (Flat vs. 2-Stage Hierarchical, Ablation, Cross-Tree, Significance)."
    )
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--features", type=Path, default=FEATURES_CACHE_PATH)
    parser.add_argument("--tables-dir", type=Path, default=REPORTS_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=REPORTS_FIGURES_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--latex", action="store_true", help="Also export LaTeX (.tex) tables.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_stage3_cv(
        manifest_path=args.manifest,
        features_path=args.features,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        n_jobs=args.n_jobs,
        n_bootstrap=args.n_bootstrap,
        export_latex=args.latex,
        seed=args.seed,
    )
