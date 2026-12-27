"""Comprehensive anti-leakage, portability, tamper-detection, and continuity tests for Stage 1."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.stage0_audit import select_train_subset_for_shortcut_probe  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_LEAFSNAP_ROOT,
    EXPECTED_LAB_IMAGE_COUNT,
    EXPECTED_SPECIES_COUNT,
    EXPECTED_UNIQUE_LEAF_COUNT,
    RANDOM_STATE,
    SELECTED_GENERA,
    SPLIT_MANIFEST_PATH,
)
from src.data.dataset import load_leafsnap_subset  # noqa: E402
from src.data.splits import (  # noqa: E402
    build_split_manifest,
    get_locked_test_df,
    get_train_df,
    iter_cross_tree_cv_splits,
    iter_leaf_cv_splits,
    load_split_manifest,
    save_split_manifest,
    validate_split_manifest,
)


def _require_manifest() -> pd.DataFrame:
    if not SPLIT_MANIFEST_PATH.is_file():
        pytest.skip(f"Split manifest not yet generated at {SPLIT_MANIFEST_PATH}")
    return load_split_manifest(SPLIT_MANIFEST_PATH)


def test_zero_leaf_leakage_between_train_and_test() -> None:
    manifest = _require_manifest()
    assert len(manifest) == EXPECTED_LAB_IMAGE_COUNT
    assert manifest["species"].nunique() == EXPECTED_SPECIES_COUNT
    assert manifest["leaf_id"].nunique() == EXPECTED_UNIQUE_LEAF_COUNT

    train_df = get_train_df(manifest)
    test_df = get_locked_test_df(manifest, allow_locked_test=True)

    train_leaves = set(train_df["leaf_id"].unique())
    test_leaves = set(test_df["leaf_id"].unique())
    assert len(train_leaves & test_leaves) == 0
    assert len(train_leaves | test_leaves) == EXPECTED_UNIQUE_LEAF_COUNT

    # Verify all shots of every physical leaf (including 4-part pi0030-04 / pi0292-01) stay together.
    assert (manifest.groupby("leaf_id")["split"].nunique() == 1).all()
    assert (test_df["cv_fold"] == -1).all()
    assert (test_df["cross_tree_fold"] == -1).all()


def test_zero_leaf_leakage_across_5_cv_folds_and_stage2_genus_coverage() -> None:
    manifest = _require_manifest()
    train_df = get_train_df(manifest)

    seen_val_indices: list[int] = []
    fold_leaf_sets: list[set[str]] = []
    for fold_id, tr_pos, va_pos in iter_leaf_cv_splits(train_df):
        tr_sub = train_df.iloc[tr_pos]
        va_sub = train_df.iloc[va_pos]
        assert len(set(tr_sub["leaf_id"]) & set(va_sub["leaf_id"])) == 0
        assert va_sub["species"].nunique() == EXPECTED_SPECIES_COUNT
        assert int(va_sub.groupby("species")["leaf_id"].nunique().min()) >= 3

        # Verify Stage-2 genus-specific specialist slicing preserves full species coverage in every fold.
        for genus in SELECTED_GENERA:
            g_all = train_df[train_df["genus"] == genus]["species"].nunique()
            assert tr_sub[tr_sub["genus"] == genus]["species"].nunique() == g_all
            assert va_sub[va_sub["genus"] == genus]["species"].nunique() == g_all

        seen_val_indices.extend(va_pos.tolist())
        fold_leaf_sets.append(set(va_sub["leaf_id"].unique()))

    assert len(fold_leaf_sets) == 5
    assert sorted(seen_val_indices) == list(range(len(train_df)))
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(fold_leaf_sets[i] & fold_leaf_sets[j]) == 0


def test_zero_tree_leakage_across_cross_tree_folds_and_acer_ginnala_exclusion() -> None:
    manifest = _require_manifest()
    train_df = get_train_df(manifest)

    # Single-tree Acer ginnala must be excluded (-1) from cross-tree CV.
    ginnala = train_df[train_df["species"] == "Acer ginnala"]
    assert not ginnala.empty
    assert (ginnala["cross_tree_fold"] == -1).all()

    splits = list(iter_cross_tree_cv_splits(train_df))
    assert len(splits) == 2
    for fold_id, tr_pos, va_pos in splits:
        tr_sub = train_df.iloc[tr_pos]
        va_sub = train_df.iloc[va_pos]
        assert len(set(tr_sub["tree_id"]) & set(va_sub["tree_id"])) == 0
        assert len(set(tr_sub["leaf_id"]) & set(va_sub["leaf_id"])) == 0
        assert tr_sub["species"].nunique() == EXPECTED_SPECIES_COUNT - 1
        assert va_sub["species"].nunique() == EXPECTED_SPECIES_COUNT - 1
        assert "Acer ginnala" not in set(va_sub["species"].unique())


def test_locked_test_access_guard_blocks_accidental_use() -> None:
    manifest = _require_manifest()
    with pytest.raises(PermissionError, match="allow_locked_test=True"):
        get_locked_test_df(manifest)

    with pytest.raises(PermissionError, match="locked test leaked"):
        list(iter_leaf_cv_splits(manifest))

    with pytest.raises(PermissionError, match="locked test leaked"):
        list(iter_cross_tree_cv_splits(manifest))


def test_manifest_portability_and_tamper_detection() -> None:
    manifest = _require_manifest()
    # Public GitHub portability guard: zero absolute host paths or backslashes.
    for col in ("image_rel_path", "segmented_rel_path"):
        assert not manifest[col].str.contains(r"\\|:|^/|\.\.", regex=True).any()

    # Tamper 1: Flip a single image's split (creating leaf_id leakage between train & test).
    tampered_split = manifest.copy()
    first_train_idx = tampered_split.index[tampered_split["split"] == "train"][0]
    tampered_split.loc[first_train_idx, "split"] = "test"
    tampered_split.loc[first_train_idx, "cv_fold"] = -1
    tampered_split.loc[first_train_idx, "cross_tree_fold"] = -1
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        validate_split_manifest(tampered_split)

    # Tamper 2: Give a locked test row a non-sentinel cv_fold.
    tampered_test = manifest.copy()
    first_test_idx = tampered_test.index[tampered_test["split"] == "test"][0]
    tampered_test.loc[first_test_idx, "cv_fold"] = 0
    with pytest.raises(ValueError, match="cv_fold"):
        validate_split_manifest(tampered_test)

    # Tamper 3: Inject an absolute Windows path.
    tampered_path = manifest.copy()
    tampered_path.loc[0, "image_rel_path"] = r"C:\Users\secret\leaf.jpg"
    with pytest.raises(ValueError, match="Unsafe or non-portable path"):
        validate_split_manifest(tampered_path)


def test_stage0_ephemeral_holdout_exact_continuity_and_determinism(tmp_path: Path) -> None:
    if not (DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt").is_file():
        pytest.skip(f"Local Leafsnap dataset not present at {DEFAULT_LEAFSNAP_ROOT}")

    manifest = _require_manifest()
    raw_df = load_leafsnap_subset(DEFAULT_LEAFSNAP_ROOT, verify_files=False)

    # Verify Stage-0 ephemeral train partition (when manifest didn't exist yet) matches locked train 100%.
    ephemeral_mask, ephem_src = select_train_subset_for_shortcut_probe(
        raw_df, split_manifest_path=tmp_path / "missing.csv", seed=RANDOM_STATE
    )
    assert ephem_src == "ephemeral_80pct_leaf_grouped_train"

    manifest_mask, manifest_src = select_train_subset_for_shortcut_probe(
        raw_df, split_manifest_path=SPLIT_MANIFEST_PATH, seed=RANDOM_STATE
    )
    assert manifest_src == "split_manifest_train"
    assert (ephemeral_mask == manifest_mask).all()

    # Verify byte-for-byte determinism and overwrite protection.
    rebuilt = build_split_manifest(raw_df, seed=RANDOM_STATE)
    pd.testing.assert_frame_equal(manifest, rebuilt)

    out_csv = tmp_path / "split_manifest.csv"
    save_split_manifest(rebuilt, path=out_csv, overwrite=False)
    # Idempotent save with identical contents succeeds.
    save_split_manifest(rebuilt, path=out_csv, overwrite=False)

    # Different contents (e.g. different seed) blocked when overwrite=False.
    alt = build_split_manifest(raw_df, seed=RANDOM_STATE + 1)
    with pytest.raises(FileExistsError):
        save_split_manifest(alt, path=out_csv, overwrite=False)
