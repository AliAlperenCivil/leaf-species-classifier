"""Unit tests for report table exporting and leakage-free shortcut CV."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.stage0_audit import (  # noqa: E402
    run_grouped_shortcut_cv,
    select_train_subset_for_shortcut_probe,
)
from src.evaluation.reporting import export_report_table  # noqa: E402


def test_export_report_table_csv_md_and_latex(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "genus": ["Acer", "Betula"],
            "n_images": [1543, 600],
            "median_iou": [0.94123, 0.92811],
            "warning": [True, False],
        }
    )
    outputs = export_report_table(
        df,
        "sample_table",
        tables_dir=tmp_path,
        export_latex=True,
        caption="Sample Caption",
    )
    assert outputs["csv"].is_file()
    assert outputs["md"].is_file()
    assert outputs["tex"].is_file()

    md_text = outputs["md"].read_text(encoding="utf-8")
    assert "| genus | n_images | median_iou | warning |" in md_text
    assert "0.9412" in md_text

    tex_text = outputs["tex"].read_text(encoding="utf-8")
    assert "\\begin{tabular}" in tex_text
    assert "\\toprule" in tex_text


def test_train_partition_and_grouped_shortcut_cv_zero_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    file_id = 1
    for sp_idx in range(5):
        for leaf_idx in range(15):
            leaf_id = f"tr{sp_idx}-{leaf_idx:02d}"
            for shot in range(4):
                rows.append(
                    {
                        "file_id": file_id,
                        "species": f"Genus{sp_idx} sp{sp_idx}",
                        "genus": f"Genus{sp_idx}",
                        "leaf_id": leaf_id,
                    }
                )
                file_id += 1
    df = pd.DataFrame(rows)

    missing_manifest = tmp_path / "does_not_exist.csv"
    train_mask, source = select_train_subset_for_shortcut_probe(
        df, split_manifest_path=missing_manifest, seed=42
    )
    assert source == "ephemeral_80pct_leaf_grouped_train"
    train_leaves = set(df.loc[train_mask, "leaf_id"])
    holdout_leaves = set(df.loc[~train_mask, "leaf_id"])
    assert len(train_leaves & holdout_leaves) == 0

    X = rng.normal(size=(len(df), 6)).astype(np.float32)
    # Inject a small signal on feature 0 for species index.
    X[:, 0] += df["species"].astype("category").cat.codes.to_numpy() * 0.8
    y = df["species"].to_numpy()
    groups = df["leaf_id"].to_numpy()

    for model_name in ("dummy_majority", "logreg_balanced", "random_forest"):
        res = run_grouped_shortcut_cv(
            X[train_mask],
            y[train_mask],
            groups[train_mask],
            model_name=model_name,
            n_splits=5,
            seed=42,
            n_jobs=1,
        )
        assert 0.0 <= res["macro_f1_mean"] <= 1.0
        assert 0.0 <= res["top1_acc_mean"] <= 1.0
        assert 0.0 <= res["top3_acc_mean"] <= 1.0
