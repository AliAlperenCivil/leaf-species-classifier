"""Stage-0 Forensic Data Audit:
1. Specimen (leaf_id) & tree (tree_id) grouping inventory check
2. Classical OpenCV segmentation IoU & calibration chart/ruler cleaning validation
3. Leakage-free calibration ruler / background shortcut CV probe
4. Automatic report table (CSV + Markdown + optional LaTeX) & 300 DPI PNG export
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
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
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
    REPORTS_TABLES_DIR,
    SELECTED_GENERA,
    SPLIT_MANIFEST_PATH,
)
from src.data.dataset import load_leafsnap_subset, summarize_inventory  # noqa: E402
from src.evaluation.reporting import export_report_table, save_report_figure  # noqa: E402
from src.features.segmentation import (  # noqa: E402
    align_official_mask,
    classify_official_mask,
    compute_binary_mask_metrics,
    segment_leaf,
)


def _region_color_edge_stats(
    lab: np.ndarray,
    hsv: np.ndarray,
    grad_mag: np.ndarray,
    gray: np.ndarray,
    region_mask: np.ndarray,
) -> np.ndarray:
    """Compute 21 classical color, luminance, and edge summary features inside a mask."""
    sel = region_mask.astype(bool)
    if not np.any(sel):
        return np.zeros(21, dtype=np.float32)

    feats: list[float] = []
    for ch in range(3):
        vals = lab[:, :, ch][sel]
        q10, q50, q90 = np.percentile(vals, [10, 50, 90])
        feats.extend([float(vals.mean()), float(vals.std()), float(q10), float(q50), float(q90)])

    for ch in (1, 2):  # HSV S and V
        vals = hsv[:, :, ch][sel]
        feats.extend([float(vals.mean()), float(vals.std())])

    g_vals = grad_mag[sel]
    gray_vals = gray[sel]
    feats.append(float((g_vals > 25.0).mean()))
    feats.append(float((gray_vals < 80).mean()))
    return np.asarray(feats, dtype=np.float32)


def _audit_single_image(row_dict: dict[str, object]) -> dict[str, object]:
    """Run segmentation validation and extract shortcut probe features for one image."""
    image_bgr = cv2.imread(str(row_dict["image_abs_path"]), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read raw image: {row_dict['image_abs_path']}")

    official_raw = cv2.imread(str(row_dict["segmented_abs_path"]), cv2.IMREAD_GRAYSCALE)
    if official_raw is None:
        raise RuntimeError(f"Failed to read official mask: {row_dict['segmented_abs_path']}")

    ih, iw = image_bgr.shape[:2]
    mh, mw = official_raw.shape[:2]

    seg = segment_leaf(image_bgr)
    gt_quality = classify_official_mask(official_raw)
    gt_aligned = align_official_mask(official_raw, (ih, iw))

    blade_metrics = compute_binary_mask_metrics(seg.blade_mask, gt_aligned)
    full_metrics = compute_binary_mask_metrics(seg.full_leaf_mask, gt_aligned)

    # Independent fixed outer calibration chart zone (right 16% OR bottom 13%) to avoid circularity.
    fixed_chart_zone = np.zeros((ih, iw), dtype=bool)
    fixed_chart_zone[:, int(0.84 * iw) :] = True
    fixed_chart_zone[int(0.87 * ih) :, :] = True

    fg_full = seg.full_leaf_mask > 0
    fg_blade = seg.blade_mask > 0
    full_px = int(fg_full.sum())
    blade_px = int(fg_blade.sum())

    full_chart_leak = (
        float((fg_full & fixed_chart_zone).sum()) / float(full_px) if full_px > 0 else 0.0
    )
    blade_chart_leak = (
        float((fg_blade & fixed_chart_zone).sum()) / float(blade_px) if blade_px > 0 else 0.0
    )

    # Shortcut probe features (computed in the same pass, strictly classical).
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    f_geometry = np.asarray(
        [float(iw), float(ih), float(iw) / float(ih), float(iw * ih)],
        dtype=np.float32,
    )
    f_chart_zone = _region_color_edge_stats(lab, hsv, grad_mag, gray, fixed_chart_zone)
    f_outside_mask = _region_color_edge_stats(lab, hsv, grad_mag, gray, ~fg_full)
    f_whole_image = _region_color_edge_stats(
        lab, hsv, grad_mag, gray, np.ones((ih, iw), dtype=bool)
    )

    return {
        "file_id": row_dict["file_id"],
        "img_w": iw,
        "img_h": ih,
        "mask_w": mw,
        "mask_h": mh,
        "aspect_ratio": float(iw) / float(ih),
        "orientation": "landscape" if iw >= ih else "portrait",
        "detected_backlit": bool(seg.is_backlit),
        "official_gt_quality": gt_quality,
        "official_non_empty": bool((official_raw > 0).any()),
        "opencv_non_empty": full_px > 0 and blade_px > 0,
        "opencv_full_area_frac": seg.foreground_ratio,
        "opencv_blade_area_frac": seg.blade_ratio,
        "chart_suppressed_frac": seg.chart_suppressed_ratio,
        "full_chart_leak_ratio": full_chart_leak,
        "blade_chart_leak_ratio": blade_chart_leak,
        "chart_cleaning_rate": 1.0 - blade_chart_leak,
        "zero_chart_contamination": blade_chart_leak <= 0.01,
        "blade_iou": blade_metrics["iou"],
        "blade_dice": blade_metrics["dice"],
        "blade_precision": blade_metrics["precision"],
        "blade_recall": blade_metrics["recall"],
        "full_iou": full_metrics["iou"],
        "full_dice": full_metrics["dice"],
        "f_geometry": f_geometry,
        "f_chart_zone": f_chart_zone,
        "f_outside_mask": f_outside_mask,
        "f_whole_image": f_whole_image,
    }


def select_train_subset_for_shortcut_probe(
    df: pd.DataFrame,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, str]:
    """Return boolean train mask for leakage-free shortcut probing.

    If ``data/processed/split_manifest.csv`` already exists, restricts strictly to
    ``split == 'train'``. Otherwise constructs an ephemeral deterministic 80%
    ``leaf_id``-grouped train partition so future locked test leaves remain untouched.
    """
    if split_manifest_path.is_file():
        manifest = pd.read_csv(split_manifest_path)
        if {"file_id", "split"}.issubset(manifest.columns):
            train_ids = set(manifest.loc[manifest["split"] == "train", "file_id"].tolist())
            mask = df["file_id"].isin(train_ids).to_numpy()
            if mask.any():
                return mask, "split_manifest_train"

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, _ = next(splitter.split(df, df["species"], df["leaf_id"]))
    mask = np.zeros(len(df), dtype=bool)
    mask[train_idx] = True
    return mask, "ephemeral_80pct_leaf_grouped_train"


def run_grouped_shortcut_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> dict[str, float]:
    """Run strictly group-isolated StratifiedGroupKFold CV inside a Pipeline."""
    classes = np.unique(y)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    macro_f1s: list[float] = []
    top1_accs: list[float] = []
    top3_accs: list[float] = []

    for tr_idx, va_idx in sgkf.split(X, y, groups):
        # Hard anti-leakage assertion on every fold.
        tr_groups = set(groups[tr_idx].tolist())
        va_groups = set(groups[va_idx].tolist())
        if tr_groups & va_groups:
            raise AssertionError("Group leakage detected between train and validation folds.")

        if model_name == "dummy_majority":
            clf = DummyClassifier(strategy="most_frequent")
        elif model_name == "logreg_balanced":
            clf = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            )
        elif model_name == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=n_jobs,
            )
        else:
            raise ValueError(f"Unsupported shortcut probe model: {model_name!r}")

        clf.fit(X[tr_idx], y[tr_idx])
        y_pred = clf.predict(X[va_idx])
        macro_f1s.append(float(f1_score(y[va_idx], y_pred, average="macro", zero_division=0)))
        top1_accs.append(float(accuracy_score(y[va_idx], y_pred)))

        if len(classes) >= 3 and hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X[va_idx])
            # Align probability columns if a fold missed a rare class (defensive).
            clf_classes = clf.classes_
            if len(clf_classes) == len(classes) and np.array_equal(clf_classes, classes):
                aligned_probs = probs
            else:
                aligned_probs = np.zeros((len(va_idx), len(classes)), dtype=np.float64)
                col_map = {c: idx for idx, c in enumerate(classes)}
                for j, c in enumerate(clf_classes):
                    aligned_probs[:, col_map[c]] = probs[:, j]
            top3_accs.append(
                float(top_k_accuracy_score(y[va_idx], aligned_probs, k=3, labels=classes))
            )
        else:
            top3_accs.append(float("nan"))

    return {
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "top1_acc_mean": float(np.mean(top1_accs)),
        "top1_acc_std": float(np.std(top1_accs)),
        "top3_acc_mean": float(np.nanmean(top3_accs)) if not np.all(np.isnan(top3_accs)) else float("nan"),
        "top3_acc_std": float(np.nanstd(top3_accs)) if not np.all(np.isnan(top3_accs)) else float("nan"),
    }


def _build_segmentation_validation_table(audit_df: pd.DataFrame) -> pd.DataFrame:
    """Build transparent multi-slice segmentation validation summary table."""
    rows: list[dict[str, object]] = []

    def _summarize_slice(slice_name: str, sub: pd.DataFrame) -> None:
        if sub.empty:
            return
        rows.append(
            {
                "slice": slice_name,
                "n_images": int(len(sub)),
                "opencv_non_empty_rate": float(sub["opencv_non_empty"].mean()),
                "chart_cleaning_rate_mean": float(sub["chart_cleaning_rate"].mean()),
                "zero_chart_contam_rate": float(sub["zero_chart_contamination"].mean()),
                "blade_iou_mean": float(sub["blade_iou"].mean()),
                "blade_iou_median": float(sub["blade_iou"].median()),
                "blade_iou_p10": float(sub["blade_iou"].quantile(0.10)),
                "blade_iou_p90": float(sub["blade_iou"].quantile(0.90)),
                "blade_dice_median": float(sub["blade_dice"].median()),
                "full_iou_median": float(sub["full_iou"].median()),
            }
        )

    valid_gt = audit_df[audit_df["official_gt_quality"] == "valid_solid_leaf_gt"]
    central_gt = audit_df[
        audit_df["official_gt_quality"].isin(["valid_solid_leaf_gt", "tiny_or_fragmented_vein"])
    ]

    _summarize_slice("ALL_UNFILTERED (incl. 53% corrupt/empty official GT)", audit_df)
    _summarize_slice("CENTRAL_OFFICIAL_GT (valid + fragmented vein)", central_gt)
    _summarize_slice("VALID_SOLID_LEAF_GT (primary clean benchmark)", valid_gt)

    for genus in SELECTED_GENERA:
        _summarize_slice(f"VALID_GT | Genus={genus}", valid_gt[valid_gt["genus"] == genus])
    for light in ("frontlit", "backlit"):
        _summarize_slice(
            f"VALID_GT | Lighting={light}",
            valid_gt[valid_gt["lighting_hint"] == light],
        )
    for batch in ("ny", "pi", "wb"):
        _summarize_slice(
            f"ALL_IMAGES | Batch={batch}",
            audit_df[audit_df["batch_prefix"] == batch],
        )

    return pd.DataFrame(rows)


def _plot_official_vs_opencv_gallery(audit_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Create 6x3 publication visual proof grid comparing official vs OpenCV masks."""
    valid_df = audit_df[audit_df["official_gt_quality"] == "valid_solid_leaf_gt"]
    picks: list[tuple[str, pd.Series]] = []

    def _pick(label: str, subset: pd.DataFrame, sort_col: str | None = None, asc: bool = False) -> None:
        if subset.empty:
            return
        if sort_col is not None:
            subset = subset.sort_values(sort_col, ascending=asc)
        picks.append((label, subset.iloc[0]))

    _pick(
        "1. Clean Valid GT Match",
        valid_df[(valid_df["genus"] == "Tilia") & (valid_df["lighting_hint"] == "frontlit")],
        "blade_iou",
        asc=False,
    )
    _pick(
        "2. Official Empty Mask Recovered",
        audit_df[(audit_df["official_gt_quality"] == "empty_zero") & (audit_df["species"] == "Acer griseum")],
        "opencv_blade_area_frac",
        asc=False,
    )
    _pick(
        "3. Official Chart-Corrupt Small Leaf",
        audit_df[
            (audit_df["official_gt_quality"] == "chart_or_border_artifact")
            & (audit_df["species"] == "Ulmus parvifolia")
        ],
        "chart_cleaning_rate",
        asc=False,
    )
    _pick(
        "4. Official Vein-Skeleton Backlit Leaf",
        audit_df[
            (audit_df["official_gt_quality"] == "tiny_or_fragmented_vein")
            & (audit_df["species"] == "Acer pensylvanicum")
        ],
        "opencv_blade_area_frac",
        asc=False,
    )
    _pick(
        "5. Compound Leaf Preservation",
        valid_df[valid_df["species"] == "Acer negundo"],
        "blade_iou",
        asc=False,
    )
    _pick(
        "6. Tall Bottom Card (pi Portrait)",
        audit_df[(audit_df["batch_prefix"] == "pi") & (audit_df["orientation"] == "portrait")],
        "chart_suppressed_frac",
        asc=False,
    )

    n_rows = len(picks)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.5, 3.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Raw Lab Image",
        "Official Leafsnap Mask (Aligned)",
        "Our OpenCV Mask (Blade / Petiole / Suppressed Chart)",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for r_idx, (case_label, row) in enumerate(picks):
        bgr = cv2.imread(str(row["image_abs_path"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        off_raw = cv2.imread(str(row["segmented_abs_path"]), cv2.IMREAD_GRAYSCALE)
        off_aligned = align_official_mask(off_raw, (ih, iw))
        seg = segment_leaf(bgr)

        # Overlay: dimmed chart zone in red tint, blade in bright green contour, petiole in cyan.
        overlay = rgb.copy().astype(np.float32)
        chart_sel = seg.chart_mask > 0
        overlay[chart_sel] = overlay[chart_sel] * 0.55 + np.array([220.0, 60.0, 60.0]) * 0.45
        blade_sel = seg.blade_mask > 0
        petiole_sel = (seg.full_leaf_mask > 0) & (~blade_sel)
        overlay[blade_sel] = overlay[blade_sel] * 0.65 + np.array([34.0, 197.0, 94.0]) * 0.35
        overlay[petiole_sel] = overlay[petiole_sel] * 0.40 + np.array([6.0, 182.0, 212.0]) * 0.60
        overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(seg.blade_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_u8, contours, -1, (0, 255, 80), 2)

        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].set_ylabel(
            f"{case_label}\n{row['species']}\n({row['stem']})",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[r_idx, 1].imshow(off_aligned, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 1].set_xlabel(
            f"Official GT status: {row['official_gt_quality']}", fontsize=8
        )
        axes[r_idx, 2].imshow(overlay_u8)
        axes[r_idx, 2].set_xlabel(
            f"Blade IoU={row['blade_iou']:.3f} | Chart Clean={row['chart_cleaning_rate']*100:.2f}%",
            fontsize=8,
        )

        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "Stage-0 Forensic Audit: Official Leafsnap Masks vs. Classical OpenCV Segmentation",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage0_official_vs_opencv_audit.png", figures_dir=figures_dir)


def _plot_iou_and_quality_breakdown(audit_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Create 2-panel quantitative figure: Official GT breakdown + OpenCV IoU boxplot."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Official Leafsnap mask quality breakdown by genus (% of images).
    quality_order = [
        "valid_solid_leaf_gt",
        "chart_or_border_artifact",
        "empty_zero",
        "tiny_or_fragmented_vein",
    ]
    quality_labels = {
        "valid_solid_leaf_gt": "Valid Solid Leaf GT",
        "chart_or_border_artifact": "Chart/Ruler Corrupted",
        "empty_zero": "Empty All-Zero Mask",
        "tiny_or_fragmented_vein": "Tiny / Vein Skeleton",
    }
    colors = ["#2a9d8f", "#e76f51", "#264653", "#e9c46a"]

    ct = (
        pd.crosstab(audit_df["genus"], audit_df["official_gt_quality"], normalize="index")
        .reindex(index=list(SELECTED_GENERA), columns=quality_order, fill_value=0.0)
        * 100.0
    )
    left = np.zeros(len(ct))
    y_pos = np.arange(len(ct))
    for q, color in zip(quality_order, colors):
        vals = ct[q].to_numpy()
        ax1.barh(y_pos, vals, left=left, label=quality_labels[q], color=color, edgecolor="white")
        for i, v in enumerate(vals):
            if v >= 8.0:
                ax1.text(
                    left[i] + v / 2.0,
                    y_pos[i],
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if q != "tiny_or_fragmented_vein" else "#222222",
                    fontsize=8.5,
                    fontweight="bold",
                )
        left += vals

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ct.index, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Official Leafsnap segmented/lab/ Masks (%)")
    ax1.set_title("A. Official Leafsnap Reference Mask Audit (N=4,427)", fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, fontsize=8.5)

    # Panel B: OpenCV Blade Mask IoU on verified valid GT masks by genus & lighting.
    valid_df = audit_df[audit_df["official_gt_quality"] == "valid_solid_leaf_gt"].copy()
    sns.boxplot(
        data=valid_df,
        x="genus",
        y="blade_iou",
        hue="lighting_hint",
        order=list(SELECTED_GENERA),
        hue_order=["frontlit", "backlit"],
        palette={"frontlit": "#457b9d", "backlit": "#f4a261"},
        showfliers=False,
        width=0.65,
        ax=ax2,
    )
    overall_med = float(valid_df["blade_iou"].median())
    clean_rate = float(audit_df["chart_cleaning_rate"].mean() * 100.0)
    ax2.axhline(overall_med, color="#1d3557", linestyle="--", linewidth=1.2)
    ax2.text(
        0.02,
        0.06,
        f"Valid GT N={len(valid_df):,}\nOverall Median IoU = {overall_med:.3f}\nChart Cleaning Rate = {clean_rate:.2f}%",
        transform=ax2.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd"},
    )
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlabel("Plant Genus")
    ax2.set_ylabel("OpenCV Blade Mask IoU vs. Clean Official GT")
    ax2.set_title("B. OpenCV Segmentation IoU on Verified Leaf GT Masks", fontweight="bold")
    ax2.legend(title="Illumination", loc="lower right", frameon=True)

    fig.tight_layout()
    return save_report_figure(fig, "stage0_iou_and_chart_cleaning.png", figures_dir=figures_dir)


def _plot_shortcut_probe(shortcut_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Create 2-panel grouped bar chart showing background/ruler shortcut predictability."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    leaf_cv = shortcut_df[shortcut_df["cv_grouping"] == "leaf_id_5fold"].copy()

    probe_order = [
        "chance_dummy",
        "image_geometry_only",
        "calibration_chart_zone_only",
        "non_leaf_background_outside_mask",
        "unmasked_whole_image",
    ]
    probe_labels = [
        "Chance\n(Dummy)",
        "Image Dims\n(W, H, Ratio)",
        "Calibration\nChart Only",
        "Outside Mask\nBackground",
        "Unmasked\nWhole Image",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)
    tasks = [
        ("genus_5class", "A. 5-Class Genus Shortcut Probe (Macro-F1)", 1.0 / 5.0),
        ("species_33class", "B. 33-Class Species Shortcut Probe (Macro-F1)", 1.0 / 33.0),
    ]

    for ax, (task_key, title, chance_f1) in zip(axes, tasks):
        sub = leaf_cv[leaf_cv["task"] == task_key]
        x = np.arange(len(probe_order))
        width = 0.36

        for offset, (model_key, label, color) in zip(
            [-width / 2, width / 2],
            [
                ("logreg_balanced", "Logistic Regression (Scaled)", "#457b9d"),
                ("random_forest", "Random Forest (Depth 12)", "#e76f51"),
            ],
        ):
            means = []
            stds = []
            for p in probe_order:
                if p == "chance_dummy":
                    row = sub[(sub["feature_set"] == p) & (sub["model"] == "dummy_majority")]
                else:
                    row = sub[(sub["feature_set"] == p) & (sub["model"] == model_key)]
                means.append(float(row["macro_f1_mean"].iloc[0]) if not row.empty else 0.0)
                stds.append(float(row["macro_f1_std"].iloc[0]) if not row.empty else 0.0)

            bars = ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=label,
                color=color,
                edgecolor="white",
            )
            for b, m in zip(bars, means):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    m + 0.015,
                    f"{m:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.axhline(chance_f1, color="#d62828", linestyle="--", linewidth=1.2, label=f"Uniform Chance ({chance_f1:.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels(probe_labels, fontsize=8.5)
        ax.set_ylim(0.0, min(1.05, max(0.55, sub["macro_f1_mean"].max() + 0.14)))
        ax.set_ylabel("5-Fold leaf_id-Grouped CV Macro-F1")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Stage-0 Background & Calibration Ruler Shortcut Audit (Train Partition Only, Zero leaf_id Leakage)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage0_background_shortcut_probe.png", figures_dir=figures_dir)


def run_stage0_audit(
    leafsnap_root: Path = DEFAULT_LEAFSNAP_ROOT,
    tables_dir: Path = REPORTS_TABLES_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    export_latex: bool = False,
    n_jobs: int = -1,
    seed: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    """Execute complete Stage-0 audit and export all tables and figures."""
    print(f"[Stage 0] Loading read-only Leafsnap metadata from: {leafsnap_root}")
    df = load_leafsnap_subset(leafsnap_root=leafsnap_root, verify_files=True)
    genus_summary_df, species_inventory_df = summarize_inventory(df)

    print(f"[Stage 0] Auditing OpenCV segmentation & official masks on {len(df):,} images...")
    worker_jobs = n_jobs if n_jobs != 0 else 1
    records = df[["file_id", "image_abs_path", "segmented_abs_path"]].to_dict("records")
    results = Parallel(n_jobs=worker_jobs, prefer="threads")(
        delayed(_audit_single_image)(rec) for rec in records
    )

    # Separate feature matrices from tabular audit metrics.
    X_geom = np.vstack([r.pop("f_geometry") for r in results])
    X_chart = np.vstack([r.pop("f_chart_zone") for r in results])
    X_bg = np.vstack([r.pop("f_outside_mask") for r in results])
    X_whole = np.vstack([r.pop("f_whole_image") for r in results])

    metrics_df = pd.DataFrame(results)
    audit_df = df.merge(metrics_df, on="file_id", how="inner", validate="one_to_one")

    # Enrich 33-species inventory with segmentation & official mask forensics.
    species_seg_stats = []
    for species, grp in audit_df.groupby("species", sort=True):
        q_counts = grp["official_gt_quality"].value_counts()
        valid_sub = grp[grp["official_gt_quality"] == "valid_solid_leaf_gt"]
        species_seg_stats.append(
            {
                "species": species,
                "official_valid_gt": int(q_counts.get("valid_solid_leaf_gt", 0)),
                "official_chart_corrupt": int(q_counts.get("chart_or_border_artifact", 0)),
                "official_empty_zero": int(q_counts.get("empty_zero", 0)),
                "official_tiny_or_vein": int(q_counts.get("tiny_or_fragmented_vein", 0)),
                "opencv_non_empty_rate": float(grp["opencv_non_empty"].mean()),
                "chart_cleaning_rate": float(grp["chart_cleaning_rate"].mean()),
                "valid_gt_blade_iou_median": (
                    float(valid_sub["blade_iou"].median()) if not valid_sub.empty else float("nan")
                ),
            }
        )
    species_audit_df = species_inventory_df.merge(
        pd.DataFrame(species_seg_stats), on="species", how="left"
    )
    seg_validation_df = _build_segmentation_validation_table(audit_df)

    # Leakage-free background / ruler shortcut probe on train partition only.
    train_mask, partition_source = select_train_subset_for_shortcut_probe(audit_df, seed=seed)
    train_df = audit_df.loc[train_mask].reset_index(drop=True)
    print(
        f"[Stage 0] Running background/ruler shortcut CV probe on {len(train_df):,} train images "
        f"({train_df['leaf_id'].nunique()} physical leaves, source={partition_source})..."
    )

    feature_sets: dict[str, np.ndarray] = {
        "chance_dummy": X_geom[train_mask],
        "image_geometry_only": X_geom[train_mask],
        "calibration_chart_zone_only": X_chart[train_mask],
        "non_leaf_background_outside_mask": X_bg[train_mask],
        "unmasked_whole_image": X_whole[train_mask],
    }

    shortcut_rows: list[dict[str, object]] = []
    rf_jobs = max(1, (os.cpu_count() or 4) // 2) if n_jobs == -1 else max(1, n_jobs)

    # 1. Primary leaf_id-grouped 5-fold CV (all 33 species).
    leaf_groups = train_df["leaf_id"].to_numpy()
    for task_name, target_col in (("genus_5class", "genus"), ("species_33class", "species")):
        y_arr = train_df[target_col].to_numpy()
        for feat_name, X_mat in feature_sets.items():
            models = ["dummy_majority"] if feat_name == "chance_dummy" else ["logreg_balanced", "random_forest"]
            for model_name in models:
                cv_res = run_grouped_shortcut_cv(
                    X_mat,
                    y_arr,
                    leaf_groups,
                    model_name=model_name,
                    n_splits=5,
                    seed=seed,
                    n_jobs=rf_jobs,
                )
                shortcut_rows.append(
                    {
                        "cv_grouping": "leaf_id_5fold",
                        "partition_source": partition_source,
                        "task": task_name,
                        "feature_set": feat_name,
                        "model": model_name,
                        "n_samples": int(len(train_df)),
                        "n_groups": int(train_df["leaf_id"].nunique()),
                        **cv_res,
                    }
                )

    # 2. Cross-tree (tree_id-grouped) sensitivity check on 32 multi-tree species (excludes Acer ginnala).
    tree_counts = train_df.groupby("species")["tree_id"].nunique()
    multi_tree_species = set(tree_counts[tree_counts >= 2].index.tolist())
    ct_mask = train_df["species"].isin(multi_tree_species).to_numpy()
    ct_df = train_df.loc[ct_mask].reset_index(drop=True)
    ct_groups = ct_df["tree_id"].to_numpy()
    for task_name, target_col in (("genus_5class", "genus"), ("species_32class_multitree", "species")):
        y_ct = ct_df[target_col].to_numpy()
        for feat_name in ("calibration_chart_zone_only", "non_leaf_background_outside_mask"):
            X_ct = feature_sets[feat_name][ct_mask]
            cv_res = run_grouped_shortcut_cv(
                X_ct,
                y_ct,
                ct_groups,
                model_name="logreg_balanced",
                n_splits=2,
                seed=seed,
                n_jobs=rf_jobs,
            )
            shortcut_rows.append(
                {
                    "cv_grouping": "tree_id_2fold_sensitivity",
                    "partition_source": partition_source,
                    "task": task_name,
                    "feature_set": feat_name,
                    "model": "logreg_balanced",
                    "n_samples": int(len(ct_df)),
                    "n_groups": int(ct_df["tree_id"].nunique()),
                    **cv_res,
                }
            )

    shortcut_df = pd.DataFrame(shortcut_rows)

    # Export all report tables (CSV + Markdown + optional LaTeX).
    print(f"[Stage 0] Exporting tables to: {tables_dir}")
    export_report_table(
        genus_summary_df,
        "stage0_inventory_summary",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-0 Dataset Inventory Summary by Genus (5 Genera, 33 Species, 4,427 Lab Images)",
    )
    export_report_table(
        species_audit_df,
        "stage0_species_audit",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-0 Per-Species Forensic Audit (33 Species: Grouping, Official Masks, and OpenCV Metrics)",
    )
    export_report_table(
        seg_validation_df,
        "stage0_segmentation_validation",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-0 Classical OpenCV Segmentation Validation vs. Official Leafsnap Reference Masks",
    )
    export_report_table(
        shortcut_df,
        "stage0_shortcut_probe",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-0 Calibration Ruler and Background Shortcut Cross-Validation Probe (Train Partition Only)",
    )

    # Export 300 DPI PNG figures.
    print(f"[Stage 0] Rendering 300 DPI PNG figures to: {figures_dir}")
    _plot_official_vs_opencv_gallery(audit_df, figures_dir=figures_dir)
    _plot_iou_and_quality_breakdown(audit_df, figures_dir=figures_dir)
    _plot_shortcut_probe(shortcut_df, figures_dir=figures_dir)

    valid_row = seg_validation_df[
        seg_validation_df["slice"] == "VALID_SOLID_LEAF_GT (primary clean benchmark)"
    ].iloc[0]
    print(
        "\n[Stage 0 DONE] "
        f"OpenCV non-empty: {audit_df['opencv_non_empty'].mean()*100:.2f}% | "
        f"Chart cleaning: {audit_df['chart_cleaning_rate'].mean()*100:.2f}% | "
        f"Valid-GT Blade Median IoU: {valid_row['blade_iou_median']:.4f} "
        f"(N={int(valid_row['n_images'])})"
    )

    return {
        "inventory_summary": genus_summary_df,
        "species_audit": species_audit_df,
        "segmentation_validation": seg_validation_df,
        "shortcut_probe": shortcut_df,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-0 Leafsnap forensic data audit.")
    parser.add_argument(
        "--leafsnap-root",
        type=Path,
        default=DEFAULT_LEAFSNAP_ROOT,
        help="Path to read-only extracted leafsnap-dataset directory.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPORTS_TABLES_DIR,
        help="Output directory for CSV/Markdown(/LaTeX) report tables.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPORTS_FIGURES_DIR,
        help="Output directory for 300 DPI PNG figures.",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also export LaTeX (.tex) table files alongside CSV and Markdown.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of worker threads/jobs (-1 uses all cores).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_stage0_audit(
        leafsnap_root=args.leafsnap_root,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        export_latex=args.latex,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )
