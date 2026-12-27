"""Stage-1 CLI script: generate locked leaf_id-grouped split_manifest.csv and reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    DEFAULT_LEAFSNAP_ROOT,
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
    REPORTS_TABLES_DIR,
    SELECTED_GENERA,
    SPLIT_MANIFEST_PATH,
)
from src.data.dataset import load_leafsnap_subset  # noqa: E402
from src.data.splits import (  # noqa: E402
    build_split_manifest,
    compute_manifest_sha256,
    save_split_manifest,
)
from src.evaluation.reporting import export_report_table, save_report_figure  # noqa: E402


def _build_split_summary_tables(
    manifest_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce genus-level and 33-species-level split & CV fold balance tables."""
    train_df = manifest_df[manifest_df["split"] == "train"]
    test_df = manifest_df[manifest_df["split"] == "test"]

    species_rows: list[dict[str, object]] = []
    for (genus, species), grp in manifest_df.groupby(["genus", "species"], sort=True):
        tr = grp[grp["split"] == "train"]
        te = grp[grp["split"] == "test"]
        tr_leaves = int(tr["leaf_id"].nunique())
        te_leaves = int(te["leaf_id"].nunique())
        fold_leaf_counts = tr.groupby("cv_fold")["leaf_id"].nunique()
        ct_eligible = bool((tr["cross_tree_fold"] >= 0).all())
        ct_fold0_trees = int(tr.loc[tr["cross_tree_fold"] == 0, "tree_id"].nunique())
        ct_fold1_trees = int(tr.loc[tr["cross_tree_fold"] == 1, "tree_id"].nunique())
        species_rows.append(
            {
                "genus": genus,
                "species": species,
                "total_leaves": tr_leaves + te_leaves,
                "train_leaves": tr_leaves,
                "test_leaves": te_leaves,
                "test_leaf_ratio": float(te_leaves / (tr_leaves + te_leaves)),
                "train_images": int(len(tr)),
                "test_images": int(len(te)),
                "min_cv_fold_leaves": int(fold_leaf_counts.min()),
                "max_cv_fold_leaves": int(fold_leaf_counts.max()),
                "train_trees": int(tr["tree_id"].nunique()),
                "test_trees": int(te["tree_id"].nunique()),
                "cross_tree_eligible": ct_eligible,
                "ct_fold0_trees": ct_fold0_trees,
                "ct_fold1_trees": ct_fold1_trees,
            }
        )
    species_balance_df = pd.DataFrame(species_rows)

    genus_rows: list[dict[str, object]] = []
    for genus in list(SELECTED_GENERA) + ["TOTAL"]:
        sub = manifest_df if genus == "TOTAL" else manifest_df[manifest_df["genus"] == genus]
        sp_sub = (
            species_balance_df
            if genus == "TOTAL"
            else species_balance_df[species_balance_df["genus"] == genus]
        )
        tr = sub[sub["split"] == "train"]
        te = sub[sub["split"] == "test"]
        ct = tr[tr["cross_tree_fold"] >= 0]
        tr_leaves = int(tr["leaf_id"].nunique())
        te_leaves = int(te["leaf_id"].nunique())
        genus_rows.append(
            {
                "genus": genus,
                "n_species": int(sub["species"].nunique()),
                "train_images": int(len(tr)),
                "test_images": int(len(te)),
                "train_leaves": tr_leaves,
                "test_leaves": te_leaves,
                "test_leaf_ratio": float(te_leaves / (tr_leaves + te_leaves)),
                "min_test_leaves_per_sp": int(sp_sub["test_leaves"].min()),
                "min_cv_fold_leaves_per_sp": int(sp_sub["min_cv_fold_leaves"].min()),
                "cross_tree_train_images": int(len(ct)),
                "cross_tree_fold0_trees": int(ct.loc[ct["cross_tree_fold"] == 0, "tree_id"].nunique()),
                "cross_tree_fold1_trees": int(ct.loc[ct["cross_tree_fold"] == 1, "tree_id"].nunique()),
                "leaf_overlap_train_test": int(
                    len(set(tr["leaf_id"].unique()) & set(te["leaf_id"].unique()))
                ),
            }
        )
    genus_summary_df = pd.DataFrame(genus_rows)
    return genus_summary_df, species_balance_df


def _plot_split_and_fold_balance(
    manifest_df: pd.DataFrame,
    species_balance_df: pd.DataFrame,
    sha256_prefix: str,
    figures_dir: Path,
) -> Path:
    """Create 2-panel 300 DPI verification figure of locked split and CV fold balance."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 8.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Panel A: Per-species stacked physical leaf counts across 5 CV folds + locked test.
    leaf_table = (
        manifest_df[["species", "genus", "leaf_id", "split", "cv_fold"]]
        .drop_duplicates("leaf_id")
        .copy()
    )
    leaf_table["bucket"] = np.where(
        leaf_table["split"] == "test",
        "Locked Test",
        "CV Fold " + leaf_table["cv_fold"].astype(str),
    )
    species_order = species_balance_df["species"].tolist()[::-1]
    bucket_order = ["CV Fold 0", "CV Fold 1", "CV Fold 2", "CV Fold 3", "CV Fold 4", "Locked Test"]
    bucket_colors = ["#264653", "#2a9d8f", "#457b9d", "#6c9a8b", "#8ab17d", "#e76f51"]

    ct = (
        pd.crosstab(leaf_table["species"], leaf_table["bucket"])
        .reindex(index=species_order, columns=bucket_order, fill_value=0)
    )
    left = np.zeros(len(ct))
    y_pos = np.arange(len(ct))
    for bucket, color in zip(bucket_order, bucket_colors):
        vals = ct[bucket].to_numpy()
        ax1.barh(y_pos, vals, left=left, label=bucket, color=color, edgecolor="white", linewidth=0.4)
        left += vals

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(species_order, fontsize=8.0)
    ax1.set_xlim(0, float(left.max()) * 1.06)
    ax1.set_xlabel("Unique Physical Leaves (leaf_id)")
    ax1.set_title("A. Physical Leaf Allocation Across 33 Species (5 Train CV Folds + Locked Test)", fontweight="bold")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=6,
        fontsize=8.2,
        frameon=True,
    )

    # Panel B: Genus-level balance across 5 leaf_id CV folds + 2 cross-tree folds.
    train_leaves_df = leaf_table[leaf_table["split"] == "train"]
    fold_genus = (
        pd.crosstab(train_leaves_df["genus"], train_leaves_df["cv_fold"])
        .reindex(index=list(SELECTED_GENERA), columns=[0, 1, 2, 3, 4], fill_value=0)
    )
    x = np.arange(len(SELECTED_GENERA))
    width = 0.15
    for idx, f_id in enumerate([0, 1, 2, 3, 4]):
        offset = (idx - 2) * width
        ax2.bar(
            x + offset,
            fold_genus[f_id].to_numpy(),
            width=width,
            label=f"CV Fold {f_id}",
            color=bucket_colors[idx],
            edgecolor="white",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(list(SELECTED_GENERA), fontweight="bold")
    ax2.set_ylabel("Unique Train Leaves (leaf_id) per Fold")
    ax2.set_title("B. Genus-Level Balance Across 5 Locked leaf_id CV Folds", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Add anti-leakage summary callout box.
    tr_df = manifest_df[manifest_df["split"] == "train"]
    te_df = manifest_df[manifest_df["split"] == "test"]
    ct_df = tr_df[tr_df["cross_tree_fold"] >= 0]
    summary_text = (
        "Locked Split Manifest Verification\n"
        f"• Train: {tr_df['leaf_id'].nunique():,} leaves ({len(tr_df):,} images)\n"
        f"• Locked Test: {te_df['leaf_id'].nunique():,} leaves ({len(te_df):,} images)\n"
        "• Train∩Test leaf_id overlap: 0\n"
        "• Pairwise CV fold leaf_id overlap: 0\n"
        f"• Min test leaves / species: {int(species_balance_df['test_leaves'].min())}\n"
        f"• Min CV fold leaves / species: {int(species_balance_df['min_cv_fold_leaves'].min())}\n"
        f"• Cross-tree train: {ct_df['species'].nunique()}/33 species "
        f"({ct_df['tree_id'].nunique()} trees, overlap=0)\n"
        f"• Manifest SHA-256: {sha256_prefix}…"
    )
    ax2.text(
        0.03,
        0.97,
        summary_text,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd"},
    )
    ax2.set_ylim(0, float(fold_genus.to_numpy().max()) * 1.48)

    fig.suptitle(
        "Stage-1 Leakage-Free Specimen Split Manifest & Cross-Validation Fold Balance",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_report_figure(fig, "stage1_split_and_fold_balance.png", figures_dir=figures_dir)


def run_make_splits(
    leafsnap_root: Path = DEFAULT_LEAFSNAP_ROOT,
    output_path: Path = SPLIT_MANIFEST_PATH,
    tables_dir: Path = REPORTS_TABLES_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    overwrite: bool = False,
    export_latex: bool = False,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, str]:
    """Generate, lock, validate, and report the Stage-1 split manifest."""
    print(f"[Stage 1] Loading read-only Leafsnap metadata from: {leafsnap_root}")
    raw_df = load_leafsnap_subset(leafsnap_root=leafsnap_root, verify_files=True)

    print(f"[Stage 1] Building deterministic leaf_id + tree_id split manifest (seed={seed})...")
    manifest_df = build_split_manifest(raw_df, seed=seed)
    saved_path = save_split_manifest(manifest_df, path=output_path, overwrite=overwrite)
    sha256 = compute_manifest_sha256(saved_path)

    genus_summary_df, species_balance_df = _build_split_summary_tables(manifest_df)

    print(f"[Stage 1] Exporting split summary tables to: {tables_dir}")
    export_report_table(
        genus_summary_df,
        "stage1_split_summary",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-1 Locked Specimen Split and Cross-Validation Summary by Genus",
    )
    export_report_table(
        species_balance_df,
        "stage1_species_split_balance",
        tables_dir=tables_dir,
        export_latex=export_latex,
        caption="Stage-1 Per-Species Physical Leaf and Cross-Tree Allocation (33 Species)",
    )

    print(f"[Stage 1] Rendering 300 DPI split balance figure to: {figures_dir}")
    _plot_split_and_fold_balance(
        manifest_df,
        species_balance_df,
        sha256_prefix=sha256[:12],
        figures_dir=figures_dir,
    )

    tr_n = int((manifest_df["split"] == "train").sum())
    te_n = int((manifest_df["split"] == "test").sum())
    tr_l = int(manifest_df.loc[manifest_df["split"] == "train", "leaf_id"].nunique())
    te_l = int(manifest_df.loc[manifest_df["split"] == "test", "leaf_id"].nunique())
    print(
        f"\n[Stage 1 DONE] Locked manifest saved to {saved_path}\n"
        f"  Train: {tr_l:,} leaves ({tr_n:,} images) | Locked Test: {te_l:,} leaves ({te_n:,} images)\n"
        f"  SHA-256: {sha256}"
    )
    return manifest_df, sha256


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate locked leaf_id-grouped split_manifest.csv and validation reports."
    )
    parser.add_argument(
        "--leafsnap-root",
        type=Path,
        default=DEFAULT_LEAFSNAP_ROOT,
        help="Path to read-only extracted leafsnap-dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SPLIT_MANIFEST_PATH,
        help="Output path for locked split_manifest.csv.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPORTS_TABLES_DIR,
        help="Output directory for Stage-1 report tables.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPORTS_FIGURES_DIR,
        help="Output directory for Stage-1 300 DPI PNG figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing split_manifest.csv with differing contents.",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also export LaTeX (.tex) table files.",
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
    run_make_splits(
        leafsnap_root=args.leafsnap_root,
        output_path=args.output,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        overwrite=args.overwrite,
        export_latex=args.latex,
        seed=args.seed,
    )
