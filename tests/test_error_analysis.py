"""Unit tests for specimen-level evaluation, ECE calibration, and forensic error slicing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.error_analysis import (  # noqa: E402
    build_per_species_test_table,
    compute_expected_calibration_error,
    compute_specimen_level_metrics,
    extract_top_confused_pairs,
    summarize_error_slices,
)


def test_specimen_level_probability_averaging_recovers_single_noisy_shot() -> None:
    classes = np.array(["Acer rubrum", "Betula nigra", "Tilia cordata"], dtype=object)
    # 1 physical leaf with 4 shots: 3 shots strongly correct, 1 shot mildly wrong -> leaf-level 100% right!
    y_true = np.array(["Acer rubrum"] * 4 + ["Betula nigra"] * 4, dtype=object)
    leaf_ids = np.array(["l1"] * 4 + ["l2"] * 4, dtype=object)
    proba = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.88, 0.06, 0.06],
            [0.92, 0.04, 0.04],
            [0.40, 0.55, 0.05],  # single noisy shot wrong
            [0.05, 0.90, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.90, 0.05],
        ],
        dtype=np.float64,
    )

    spec = compute_specimen_level_metrics(y_true, proba, classes, leaf_ids)
    assert spec["n_leaves"] == 2
    assert spec["leaf_top1_acc"] == 1.0


def test_expected_calibration_error_and_bins_accounting() -> None:
    classes = np.array(["A", "B", "C"], dtype=object)
    # 10 predictions all at conf=0.80, with 8/10 exact accuracy -> ECE == 0.0!
    y_true = np.array(["A"] * 8 + ["B"] * 2, dtype=object)
    proba = np.tile(np.array([[0.80, 0.10, 0.10]]), (10, 1))
    ece, bins_df = compute_expected_calibration_error(y_true, proba, classes, n_bins=10)
    assert abs(ece) < 1e-12
    assert int(bins_df["n_samples"].sum()) == 10

    # Overconfident wrong predictions -> positive ECE.
    y_wrong = np.array(["B"] * 10, dtype=object)
    ece_bad, _ = compute_expected_calibration_error(y_wrong, proba, classes, n_bins=10)
    assert abs(ece_bad - 0.80) < 1e-12


def test_per_species_confused_pairs_and_error_slicing() -> None:
    classes = np.array(
        ["Acer palmatum", "Acer rubrum", "Betula lenta", "Betula nigra"], dtype=object
    )
    train_df = pd.DataFrame(
        {
            "species": ["Acer palmatum", "Acer rubrum", "Betula lenta", "Betula nigra"],
            "genus": ["Acer", "Acer", "Betula", "Betula"],
            "tree_id": ["t1", "t2", "t3", "t4"],
        }
    )
    eval_df = pd.DataFrame(
        {
            "species": ["Acer palmatum", "Acer rubrum", "Betula lenta", "Betula nigra"],
            "genus": ["Acer", "Acer", "Betula", "Betula"],
            "leaf_id": ["l1", "l2", "l3", "l4"],
            "tree_id": ["t1", "t99_unseen", "t3", "t4"],
            "lighting_hint": ["frontlit", "backlit", "frontlit", "backlit"],
        }
    )
    # Row 0 right (conf 0.9), Row 1 Type-II sibling error (conf 0.6), Row 2 Type-I cross-genus error (conf 0.55), Row 3 right (conf 0.95).
    p_soft = np.array(
        [
            [0.90, 0.05, 0.03, 0.02],
            [0.60, 0.30, 0.05, 0.05],  # true Acer rubrum -> pred Acer palmatum (Type-II)
            [0.55, 0.05, 0.35, 0.05],  # true Betula lenta -> pred Acer palmatum (Type-I)
            [0.01, 0.02, 0.02, 0.95],
        ],
        dtype=np.float64,
    )

    sp_tbl = build_per_species_test_table(eval_df, train_df, classes, p_soft, p_soft, p_soft)
    assert len(sp_tbl) == 4
    assert int(sp_tbl.loc[sp_tbl["species"] == "Acer rubrum", "n_unseen_tree_images"].iloc[0]) == 1
    assert int(sp_tbl.loc[sp_tbl["species"] == "Acer palmatum", "n_unseen_tree_images"].iloc[0]) == 0

    pairs = extract_top_confused_pairs(
        eval_df["species"].to_numpy(), classes[np.argmax(p_soft, axis=1)], top_n=10
    )
    assert len(pairs) == 2
    assert set(pairs["error_type"].tolist()) == {"Type-I Cross-Genus", "Type-II Intra-Genus Sibling"}

    slices = summarize_error_slices(eval_df, train_df, p_soft, classes, tau_warn=0.80)
    hi_row = slices[slices["slice_name"].str.startswith("high_conf")].iloc[0]
    lo_row = slices[slices["slice_name"].str.startswith("low_conf")].iloc[0]
    assert int(hi_row["n_images"]) == 2 and float(hi_row["top1_acc"]) == 1.0
    assert int(lo_row["n_images"]) == 2 and float(lo_row["top1_acc"]) == 0.0
    unseen_row = slices[slices["slice_name"] == "unseen_tree_id"].iloc[0]
    assert int(unseen_row["n_images"]) == 1 and int(unseen_row["type2_sibling_err"]) == 1
