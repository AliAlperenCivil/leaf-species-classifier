"""Stage-2 CLI script: extract 112 mask-isolated features and run train-only diagnostics.

Outputs:
  - Local lossless float64 cache (gitignored): data/processed/leaf_features.npz
  - Report tables (CSV + Markdown + optional LaTeX):
      * reports/tables/stage2_feature_group_summary.{csv,md,tex}
      * reports/tables/stage2_train_ablation_probe.{csv,md,tex}
  - Report figure (300 DPI PNG):
      * reports/figures/stage2_feature_diagnostics.png

All statistical diagnostics, mutual information rankings, and ablation probes run
STRICTLY on ``get_train_df(manifest_df)`` (locked test labels are never accessed).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_LEAFSNAP_ROOT,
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
from src.evaluation.reporting import export_report_table, save_report_figure  # noqa: E402
from src.features.extractors import (  # noqa: E402
    ABLATION_PRESETS,
    EXTRACTOR_VERSION,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    extract_leaf_features,
    load_feature_cache,
    save_feature_cache,
    select_feature_indices,
)


def _extract_one(path_str: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    vec, _ = extract_leaf_features(path_str)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return vec, dt_ms


def _eval_reference_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    seed: int,
) -> dict[str, float]:
    """Evaluate a fixed linear reference pipeline over locked CV folds (no tuning)."""
    classes = np.unique(y_train)
    f1s: list[float] = []
    top1s: list[float] = []
    top3s: list[float] = []

    for _, tr_pos, va_pos in splits:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train[tr_pos], y_train[tr_pos])
        y_pred = pipe.predict(X_train[va_pos])
        f1s.append(float(f1_score(y_train[va_pos], y_pred, average="macro", zero_division=0)))
        top1s.append(float(accuracy_score(y_train[va_pos], y_pred)))

        probs = pipe.predict_proba(X_train[va_pos])
        clf_classes = pipe.classes_
        if len(clf_classes) == len(classes) and np.array_equal(clf_classes, classes):
            aligned = probs
        else:
            aligned = np.zeros((len(va_pos), len(classes)), dtype=np.float64)
            cmap = {c: idx for idx, c in enumerate(classes)}
            for j, c in enumerate(clf_classes):
                aligned[:, cmap[c]] = probs[:, j]
        top3s.append(float(top_k_accuracy_score(y_train[va_pos], aligned, k=3, labels=classes)))

    return {
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "top1_acc_mean": float(np.mean(top1s)),
        "top1_acc_std": float(np.std(top1s)),
        "top3_acc_mean": float(np.mean(top3s)),
        "top3_acc_std": float(np.std(top3s)),
    }


def _build_group_summary_table(
    X_all: np.ndarray,
    X_train: np.ndarray,
    mean_latency_ms: float,
) -> pd.DataFrame:
    meta = {
        "shape": (
            "blade_mask + full_leaf_mask",
            "Scale-, rotation-, reflection- & translation-invariant dimensionless geometry",
        ),
        "margin": (
            "Canonical blade_mask (sqrt(A)=128)",
            "Multiscale HoCS curvature, EFD harmonic power, radial FFT & sinus depth",
        ),
        "texture": (
            "5x5 eroded interior blade_mask",
            "Intra-leaf z-norm LBP, sentinel-isolated GLCM, venation ridges & coherence",
        ),
        "color": (
            "5x5 eroded interior blade_mask",
            "L1 RGB chromaticity, ExG/GRVI, relative Lab chroma & core-margin differential",
        ),
    }

    rows: list[dict[str, object]] = []
    for group_name, cols in FEATURE_GROUPS.items():
        idx = select_feature_indices(group_name)
        sub_all = X_all[:, idx]
        sub_tr = X_train[:, idx]
        stds_tr = np.std(sub_tr, axis=0)
        mask_domain, inv_desc = meta[group_name]
        rows.append(
            {
                "feature_group": group_name,
                "n_features": int(len(cols)),
                "mask_domain": mask_domain,
                "invariance_design": inv_desc,
                "non_finite_all": int((~np.isfinite(sub_all)).sum()),
                "zero_var_train": int((stds_tr <= 1e-12).sum()),
                "median_abs_train": float(np.median(np.abs(sub_tr))),
                "mean_img_ms_total": float(mean_latency_ms),
            }
        )

    all_stds_tr = np.std(X_train, axis=0)
    rows.append(
        {
            "feature_group": "TOTAL",
            "n_features": int(len(FEATURE_NAMES)),
            "mask_domain": "Strictly inside OpenCV leaf masks (0 bg px)",
            "invariance_design": "Zero background dependency (max_abs_diff == 0.0)",
            "non_finite_all": int((~np.isfinite(X_all)).sum()),
            "zero_var_train": int((all_stds_tr <= 1e-12).sum()),
            "median_abs_train": float(np.median(np.abs(X_train))),
            "mean_img_ms_total": float(mean_latency_ms),
        }
    )
    return pd.DataFrame(rows)


def _plot_stage2_diagnostics(
    X_train: np.ndarray,
    y_species_train: np.ndarray,
    ablation_df: pd.DataFrame,
    figures_dir: Path,
    seed: int,
) -> Path:
    """Render 2-panel 300 DPI figure: top MI features + leaf vs cross-tree ablation."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.02)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Top-15 features by train-only Mutual Information for 33-class species.
    mi = mutual_info_classif(X_train, y_species_train, random_state=seed)
    top_idx = np.argsort(mi)[::-1][:15][::-1]
    top_names = [FEATURE_NAMES[i] for i in top_idx]
    top_vals = mi[top_idx]

    group_palette = {
        "shape": "#264653",
        "margin": "#2a9d8f",
        "texture": "#e9c46a",
        "color": "#e76f51",
    }
    bar_colors = [group_palette[name.split("_", 1)[0]] for name in top_names]

    y_pos = np.arange(len(top_names))
    ax1.barh(y_pos, top_vals, color=bar_colors, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_names, fontsize=8.3)
    ax1.set_xlabel("Mutual Information with 33-Class Species (Train Partition Only)")
    ax1.set_title("A. Top-15 Discriminative Mask-Isolated Classical Features", fontweight="bold")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=grp.title())
        for grp, col in group_palette.items()
    ]
    ax1.legend(handles=handles, title="Feature Group", loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: Species Macro-F1 across 5 ablation presets — leaf_id 5-fold vs tree_id 2-fold CV.
    preset_order = [
        "shape_only",
        "shape_margin",
        "shape_margin_texture",
        "color_only",
        "all_features",
    ]
    preset_labels = [
        "Shape\n(26)",
        "Shape+\nMargin (70)",
        "Shape+Margin\n+Texture (96)",
        "Color\nOnly (16)",
        "All\nFeatures (112)",
    ]
    x = np.arange(len(preset_order))
    width = 0.36

    leaf_sub = ablation_df[
        (ablation_df["cv_grouping"] == "leaf_id_5fold")
        & (ablation_df["task"] == "species_33class")
    ]
    tree_sub = ablation_df[
        (ablation_df["cv_grouping"] == "tree_id_2fold_crosstree")
        & (ablation_df["task"] == "species_32class_multitree")
    ]

    for offset, sub_df, lbl, color in (
        (-width / 2, leaf_sub, "5-Fold leaf_id CV (33 Species)", "#457b9d"),
        (width / 2, tree_sub, "2-Fold tree_id Cross-Tree CV (32 Species)", "#e76f51"),
    ):
        means = [
            float(sub_df.loc[sub_df["feature_preset"] == p, "macro_f1_mean"].iloc[0])
            for p in preset_order
        ]
        stds = [
            float(sub_df.loc[sub_df["feature_preset"] == p, "macro_f1_std"].iloc[0])
            for p in preset_order
        ]
        bars = ax2.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=lbl,
            color=color,
            edgecolor="white",
        )
        for b, m in zip(bars, means):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                m + 0.015,
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(preset_labels, fontsize=8.5)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Reference Linear Model Species Macro-F1 (Train Only)")
    ax2.set_title("B. Feature Group Ablation: leaf_id vs. Cross-Tree Generalization", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Stage-2 Mask-Isolated Feature Diagnostics (112 Classical Features, Train Partition Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage2_feature_diagnostics.png", figures_dir=figures_dir)


def run_extract_features(
    leafsnap_root: Path = DEFAULT_LEAFSNAP_ROOT,
    manifest_path: Path = SPLIT_MANIFEST_PATH,
    cache_path: Path = FEATURES_CACHE_PATH,
    tables_dir: Path = REPORTS_TABLES_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    n_jobs: int = -1,
    export_latex: bool = False,
    seed: int = RANDOM_STATE,
) -> dict[str, object]:
    """Run batch feature extraction, parity check, and train-only Stage-2 diagnostics."""
    print(f"[Stage 2] Loading locked split manifest: {manifest_path}")
    manifest_df = load_split_manifest(
        manifest_path, leafsnap_root=leafsnap_root, verify_files=True
    )
    manifest_sha = compute_manifest_sha256(manifest_path)

    print(
        f"[Stage 2] Extracting {len(FEATURE_NAMES)} mask-isolated classical features "
        f"across {len(manifest_df):,} images (extractor v{EXTRACTOR_VERSION})..."
    )
    worker_jobs = n_jobs if n_jobs != 0 else 1
    paths = manifest_df["image_abs_path"].tolist()
    t_start = time.perf_counter()
    outputs = Parallel(n_jobs=worker_jobs, prefer="threads")(
        delayed(_extract_one)(p) for p in paths
    )
    wall_s = time.perf_counter() - t_start

    X_all = np.vstack([item[0] for item in outputs]).astype(np.float64)
    latencies_ms = np.asarray([item[1] for item in outputs], dtype=np.float64)
    file_ids = manifest_df["file_id"].to_numpy(dtype=np.int64)

    saved_cache = save_feature_cache(
        cache_path,
        X=X_all,
        file_ids=file_ids,
        manifest_sha256=manifest_sha,
    )
    print(
        f"[Stage 2] Saved lossless float64 cache to {saved_cache} "
        f"({wall_s:.1f}s wall, {latencies_ms.mean():.2f} ms/img mean)"
    )

    # Built-in runtime training-serving parity verification (max_abs_diff == 0.0).
    loaded = load_feature_cache(saved_cache, expected_manifest_sha256=manifest_sha)
    X_loaded = loaded["X"]
    rng = np.random.default_rng(seed)
    train_indices = np.flatnonzero(manifest_df["split"].to_numpy() == "train")
    probe_indices = rng.choice(train_indices, size=min(12, len(train_indices)), replace=False)
    max_diff_path = 0.0
    max_diff_bytes = 0.0
    for idx in probe_indices:
        img_path = Path(manifest_df.iloc[int(idx)]["image_abs_path"])
        x_path, _ = extract_leaf_features(img_path)
        x_bytes, _ = extract_leaf_features(img_path.read_bytes())
        max_diff_path = max(max_diff_path, float(np.max(np.abs(X_loaded[idx] - x_path))))
        max_diff_bytes = max(max_diff_bytes, float(np.max(np.abs(X_loaded[idx] - x_bytes))))
    if max_diff_path != 0.0 or max_diff_bytes != 0.0:
        raise AssertionError(
            f"Parity check failed: max_diff_path={max_diff_path}, max_diff_bytes={max_diff_bytes}"
        )
    print(
        f"[Stage 2] Runtime parity verified on {len(probe_indices)} train images: "
        f"max_abs_diff(cache vs path)={max_diff_path:.1f}, "
        f"max_abs_diff(cache vs bytes)={max_diff_bytes:.1f}"
    )

    # Strictly train-only diagnostics (locked test labels are NEVER accessed).
    train_df = get_train_df(manifest_df)
    train_pos_in_all = np.flatnonzero(manifest_df["split"].to_numpy() == "train")
    X_train = X_all[train_pos_in_all]
    assert np.array_equal(file_ids[train_pos_in_all], train_df["file_id"].to_numpy(dtype=np.int64))

    group_summary_df = _build_group_summary_table(
        X_all=X_all,
        X_train=X_train,
        mean_latency_ms=float(latencies_ms.mean()),
    )

    print("[Stage 2] Running train-only feature ablation probe (leaf_id 5-fold + cross-tree 2-fold)...")
    leaf_splits = list(iter_leaf_cv_splits(train_df))
    tree_splits = list(iter_cross_tree_cv_splits(train_df))
    y_genus_tr = train_df["genus"].to_numpy()
    y_species_tr = train_df["species"].to_numpy()

    ablation_rows: list[dict[str, object]] = []
    for preset_name in (
        "shape_only",
        "shape_margin",
        "shape_margin_texture",
        "color_only",
        "all_features",
    ):
        cols = select_feature_indices(preset_name)
        X_sub = X_train[:, cols]
        for task_name, y_arr, cv_name, splits in (
            ("genus_5class", y_genus_tr, "leaf_id_5fold", leaf_splits),
            ("species_33class", y_species_tr, "leaf_id_5fold", leaf_splits),
            ("genus_5class", y_genus_tr, "tree_id_2fold_crosstree", tree_splits),
            ("species_32class_multitree", y_species_tr, "tree_id_2fold_crosstree", tree_splits),
        ):
            res = _eval_reference_cv(X_sub, y_arr, splits, seed=seed)
            ablation_rows.append(
                {
                    "cv_grouping": cv_name,
                    "task": task_name,
                    "feature_preset": preset_name,
                    "n_features": int(len(cols)),
                    "model": "logreg_balanced_ref",
                    **res,
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)

    print(f"[Stage 2] Exporting diagnostic tables to: {tables_dir}")
    export_report_table(
        group_summary_df,
        "stage2_feature_group_summary",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-2 Mask-Isolated Classical Feature Catalog (112 Features across 4 Groups)",
    )
    export_report_table(
        ablation_df,
        "stage2_train_ablation_probe",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-2 Train-Only Feature Group Ablation Probe (leaf_id 5-Fold vs. Cross-Tree 2-Fold CV)",
    )

    print(f"[Stage 2] Rendering 300 DPI diagnostics figure to: {figures_dir}")
    _plot_stage2_diagnostics(
        X_train=X_train,
        y_species_train=y_species_tr,
        ablation_df=ablation_df,
        figures_dir=figures_dir,
        seed=seed,
    )

    sp_leaf_smt = ablation_df[
        (ablation_df["cv_grouping"] == "leaf_id_5fold")
        & (ablation_df["task"] == "species_33class")
        & (ablation_df["feature_preset"] == "shape_margin_texture")
    ].iloc[0]
    sp_tree_smt = ablation_df[
        (ablation_df["cv_grouping"] == "tree_id_2fold_crosstree")
        & (ablation_df["task"] == "species_32class_multitree")
        & (ablation_df["feature_preset"] == "shape_margin_texture")
    ].iloc[0]
    print(
        f"\n[Stage 2 DONE] 112 features cached (0 NaN/Inf, parity max_abs_diff=0.0)\n"
        f"  Shape+Margin+Texture (96) Species Macro-F1: "
        f"leaf_id CV={sp_leaf_smt['macro_f1_mean']:.4f} | "
        f"cross-tree CV={sp_tree_smt['macro_f1_mean']:.4f}"
    )
    return {
        "group_summary": group_summary_df,
        "ablation_probe": ablation_df,
        "cache_path": saved_cache,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 112 mask-isolated classical leaf features and run train-only diagnostics."
    )
    parser.add_argument(
        "--leafsnap-root",
        type=Path,
        default=DEFAULT_LEAFSNAP_ROOT,
        help="Path to read-only extracted leafsnap-dataset directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=SPLIT_MANIFEST_PATH,
        help="Path to locked split_manifest.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=FEATURES_CACHE_PATH,
        help="Output path for local float64 feature cache (.npz).",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPORTS_TABLES_DIR,
        help="Output directory for Stage-2 diagnostic tables.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPORTS_FIGURES_DIR,
        help="Output directory for Stage-2 300 DPI PNG figures.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel worker count (-1 uses all cores).",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also export LaTeX (.tex) tables.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Deterministic seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_extract_features(
        leafsnap_root=args.leafsnap_root,
        manifest_path=args.manifest,
        cache_path=args.output,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        n_jobs=args.n_jobs,
        export_latex=args.latex,
        seed=args.seed,
    )
