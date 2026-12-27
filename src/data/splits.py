"""Leakage-free specimen-grouped (leaf_id) & cross-tree (tree_id) split management.

Freezes the locked train/test split and unified internal CV folds in
``data/processed/split_manifest.csv`` (ADR-02, ADR-04, ADR-07).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    EXPECTED_LAB_IMAGE_COUNT,
    EXPECTED_SPECIES_COUNT,
    EXPECTED_UNIQUE_LEAF_COUNT,
    RANDOM_STATE,
    SELECTED_GENERA,
    SPLIT_MANIFEST_PATH,
)
from src.data.dataset import _resolve_confined_path

MANIFEST_COLUMNS: tuple[str, ...] = (
    "file_id",
    "genus",
    "species",
    "tree_id",
    "leaf_id",
    "shot_str",
    "shot_num",
    "lighting_hint",
    "batch_prefix",
    "split",
    "cv_fold",
    "cross_tree_fold",
    "image_rel_path",
    "segmented_rel_path",
)


def _normalize_portable_rel_path(raw_path: str) -> str:
    """Convert path separators to POSIX and reject unsafe or absolute paths."""
    normalized = str(raw_path).strip().replace("\\", "/")
    if not normalized or ":" in normalized or normalized.startswith("/"):
        raise ValueError(f"Non-portable or absolute path forbidden in manifest: {raw_path!r}")
    parts = normalized.split("/")
    if ".." in parts:
        raise ValueError(f"Parent traversal segment forbidden in manifest: {raw_path!r}")
    return normalized


def build_split_manifest(
    df: pd.DataFrame,
    seed: int = RANDOM_STATE,
    n_cv_folds: int = 5,
    n_cross_tree_folds: int = 2,
    expect_full_subset: bool = True,
) -> pd.DataFrame:
    """Build deterministic train/test + primary leaf_id CV + cross-tree CV manifest.

    Uses the exact same outer ``StratifiedGroupKFold(n_splits=5, shuffle=True,
    random_state=seed)`` split as Stage-0's ephemeral holdout so that all 221
    locked test physical leaves (888 images) remain 100% untouched retroactively.
    """
    required_input = {
        "file_id",
        "genus",
        "species",
        "tree_id",
        "leaf_id",
        "shot_str",
        "shot_num",
        "lighting_hint",
        "batch_prefix",
        "image_rel_path",
        "segmented_rel_path",
    }
    missing = required_input - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset DataFrame missing required columns: {sorted(missing)}")

    work = (
        df.sort_values(["genus", "species", "leaf_id", "shot_str", "file_id"])
        .reset_index(drop=True)
        .copy()
    )
    work["shot_str"] = work["shot_str"].astype(str)
    work["image_rel_path"] = work["image_rel_path"].map(_normalize_portable_rel_path)
    work["segmented_rel_path"] = work["segmented_rel_path"].map(_normalize_portable_rel_path)

    # 1. Outer 80/20 leaf_id-grouped stratified holdout (Fold 0 -> locked test).
    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(
        outer_splitter.split(work, work["species"], work["leaf_id"])
    )

    split_col = np.full(len(work), "train", dtype=object)
    split_col[test_idx] = "test"
    work["split"] = split_col

    # 2. Inner 5-fold primary leaf_id-grouped CV strictly inside train (test = -1).
    cv_fold = np.full(len(work), -1, dtype=np.int64)
    train_positions = np.flatnonzero(work["split"].to_numpy() == "train")
    train_slice = work.iloc[train_positions]

    inner_splitter = StratifiedGroupKFold(
        n_splits=n_cv_folds, shuffle=True, random_state=seed
    )
    for fold_id, (_, va_rel_idx) in enumerate(
        inner_splitter.split(train_slice, train_slice["species"], train_slice["leaf_id"])
    ):
        cv_fold[train_positions[va_rel_idx]] = int(fold_id)
    work["cv_fold"] = cv_fold

    # 3. Inner 2-fold cross-tree (tree_id-grouped) sensitivity CV inside train for multi-tree species.
    cross_tree_fold = np.full(len(work), -1, dtype=np.int64)
    sp_tree_counts = train_slice.groupby("species")["tree_id"].nunique()
    multi_tree_species = set(sp_tree_counts[sp_tree_counts >= n_cross_tree_folds].index.tolist())

    ct_mask = (work["split"].to_numpy() == "train") & (
        work["species"].isin(multi_tree_species).to_numpy()
    )
    ct_positions = np.flatnonzero(ct_mask)
    if ct_positions.size > 0:
        ct_slice = work.iloc[ct_positions]
        tree_splitter = StratifiedGroupKFold(
            n_splits=n_cross_tree_folds, shuffle=True, random_state=seed
        )
        for fold_id, (_, va_rel_idx) in enumerate(
            tree_splitter.split(ct_slice, ct_slice["species"], ct_slice["tree_id"])
        ):
            cross_tree_fold[ct_positions[va_rel_idx]] = int(fold_id)
    work["cross_tree_fold"] = cross_tree_fold

    manifest = work.loc[:, list(MANIFEST_COLUMNS)].copy()
    validate_split_manifest(
        manifest,
        expect_full_subset=expect_full_subset,
        n_cv_folds=n_cv_folds,
        n_cross_tree_folds=n_cross_tree_folds,
    )
    return manifest


def validate_split_manifest(
    manifest_df: pd.DataFrame,
    expect_full_subset: bool = True,
    n_cv_folds: int = 5,
    n_cross_tree_folds: int = 2,
) -> None:
    """Enforce 10 strict schema, portability, and anti-leakage invariants."""
    # Invariant 1: Exact columns, non-nulls, unique file_id, valid split labels.
    if tuple(manifest_df.columns) != MANIFEST_COLUMNS:
        raise ValueError(
            f"Manifest columns mismatch: got {tuple(manifest_df.columns)}, "
            f"expected {MANIFEST_COLUMNS}"
        )
    if manifest_df.isna().any().any():
        bad_cols = manifest_df.columns[manifest_df.isna().any()].tolist()
        raise ValueError(f"Manifest contains NaN values in columns: {bad_cols}")
    if manifest_df["file_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate file_id entries.")

    valid_splits = {"train", "test"}
    observed_splits = set(manifest_df["split"].unique().tolist())
    if observed_splits != valid_splits:
        raise ValueError(f"Expected split values {valid_splits}, found {observed_splits}")

    if expect_full_subset:
        if len(manifest_df) != EXPECTED_LAB_IMAGE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_LAB_IMAGE_COUNT} rows, found {len(manifest_df)}"
            )
        if manifest_df["species"].nunique() != EXPECTED_SPECIES_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_SPECIES_COUNT} species, found {manifest_df['species'].nunique()}"
            )
        if set(manifest_df["genus"].unique().tolist()) != set(SELECTED_GENERA):
            raise ValueError("Manifest genera do not match SELECTED_GENERA.")
        if manifest_df["leaf_id"].nunique() != EXPECTED_UNIQUE_LEAF_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_UNIQUE_LEAF_COUNT} unique leaves, "
                f"found {manifest_df['leaf_id'].nunique()}"
            )

    # Invariant 2: Portable POSIX relative paths only (no host filesystem leakage).
    for col in ("image_rel_path", "segmented_rel_path"):
        for val in manifest_df[col].astype(str):
            if "\\" in val or ":" in val or val.startswith("/") or ".." in val.split("/"):
                raise ValueError(f"Unsafe or non-portable path in {col}: {val!r}")

    train_df = manifest_df[manifest_df["split"] == "train"]
    test_df = manifest_df[manifest_df["split"] == "test"]

    # Invariant 3: Zero leaf_id overlap between train and test.
    train_leaves = set(train_df["leaf_id"].unique().tolist())
    test_leaves = set(test_df["leaf_id"].unique().tolist())
    leaf_overlap = train_leaves & test_leaves
    if leaf_overlap:
        raise ValueError(
            f"DATA LEAKAGE: {len(leaf_overlap)} leaf_id(s) appear in both train and test!"
        )

    # Invariant 4: Every physical leaf_id belongs atomically to one species, split, cv_fold, cross_tree_fold.
    for col in ("species", "split", "cv_fold", "cross_tree_fold"):
        n_per_leaf = manifest_df.groupby("leaf_id")[col].nunique()
        if int((n_per_leaf > 1).sum()) > 0:
            raise ValueError(
                f"DATA LEAKAGE: leaf_id spans multiple values of {col!r}!"
            )

    # Invariant 5: Locked test quarantine (cv_fold == -1, cross_tree_fold == -1).
    if not (test_df["cv_fold"] == -1).all():
        raise ValueError("Locked test rows must all have cv_fold == -1.")
    if not (test_df["cross_tree_fold"] == -1).all():
        raise ValueError("Locked test rows must all have cross_tree_fold == -1.")
    expected_folds = set(range(n_cv_folds))
    observed_train_folds = set(train_df["cv_fold"].astype(int).unique().tolist())
    if observed_train_folds != expected_folds:
        raise ValueError(
            f"Train cv_fold values {observed_train_folds} do not match {expected_folds}."
        )

    # Invariant 6: Pairwise leaf_id disjointness across all primary cv_folds.
    fold_leaf_sets = {
        f: set(train_df.loc[train_df["cv_fold"] == f, "leaf_id"].unique().tolist())
        for f in range(n_cv_folds)
    }
    for f1 in range(n_cv_folds):
        for f2 in range(f1 + 1, n_cv_folds):
            inter = fold_leaf_sets[f1] & fold_leaf_sets[f2]
            if inter:
                raise ValueError(
                    f"DATA LEAKAGE: cv_fold {f1} and {f2} share {len(inter)} leaf_id(s)!"
                )

    # Invariant 7: Complete species coverage in train, test, and every cv_fold.
    all_species = set(manifest_df["species"].unique().tolist())
    if set(train_df["species"].unique().tolist()) != all_species:
        raise ValueError("Train split is missing one or more species.")
    if set(test_df["species"].unique().tolist()) != all_species:
        raise ValueError("Test split is missing one or more species.")
    if expect_full_subset:
        min_test_leaves = int(test_df.groupby("species")["leaf_id"].nunique().min())
        if min_test_leaves < 4:
            raise ValueError(f"Expected >= 4 test leaves per species, got {min_test_leaves}.")

    for f in range(n_cv_folds):
        f_df = train_df[train_df["cv_fold"] == f]
        if set(f_df["species"].unique().tolist()) != all_species:
            raise ValueError(f"cv_fold {f} is missing one or more species.")
        if expect_full_subset:
            min_fold_leaves = int(f_df.groupby("species")["leaf_id"].nunique().min())
            if min_fold_leaves < 3:
                raise ValueError(
                    f"Expected >= 3 leaves per species in cv_fold {f}, got {min_fold_leaves}."
                )

    # Invariant 8 & 9 & 10: Cross-tree isolation, tree atomicity, and single-tree handling.
    sp_train_trees = train_df.groupby("species")["tree_id"].nunique()
    single_tree_sp = set(sp_train_trees[sp_train_trees < n_cross_tree_folds].index.tolist())
    multi_tree_sp = set(sp_train_trees[sp_train_trees >= n_cross_tree_folds].index.tolist())

    if single_tree_sp:
        st_rows = train_df[train_df["species"].isin(single_tree_sp)]
        if not (st_rows["cross_tree_fold"] == -1).all():
            raise ValueError(
                f"Single-tree species {sorted(single_tree_sp)} must have cross_tree_fold == -1."
            )

    mt_rows = train_df[train_df["species"].isin(multi_tree_sp)]
    expected_ct_folds = set(range(n_cross_tree_folds))
    if not mt_rows.empty:
        observed_ct = set(mt_rows["cross_tree_fold"].astype(int).unique().tolist())
        if observed_ct != expected_ct_folds:
            raise ValueError(
                f"Multi-tree train rows have cross_tree_fold {observed_ct}, expected {expected_ct_folds}."
            )
        # Every tree_id in train belongs atomically to a single cross_tree_fold.
        if int((train_df.groupby("tree_id")["cross_tree_fold"].nunique() > 1).sum()) > 0:
            raise ValueError("DATA LEAKAGE: tree_id spans multiple cross_tree_fold values!")

        ct_tree_sets = {
            f: set(mt_rows.loc[mt_rows["cross_tree_fold"] == f, "tree_id"].unique().tolist())
            for f in range(n_cross_tree_folds)
        }
        for f1 in range(n_cross_tree_folds):
            for f2 in range(f1 + 1, n_cross_tree_folds):
                if ct_tree_sets[f1] & ct_tree_sets[f2]:
                    raise ValueError(
                        f"DATA LEAKAGE: cross_tree_fold {f1} and {f2} share tree_id(s)!"
                    )
        for f in range(n_cross_tree_folds):
            f_sp = set(mt_rows.loc[mt_rows["cross_tree_fold"] == f, "species"].unique().tolist())
            if f_sp != multi_tree_sp:
                missing_sp = sorted(multi_tree_sp - f_sp)
                raise ValueError(
                    f"cross_tree_fold {f} is missing multi-tree species: {missing_sp}"
                )


def compute_manifest_sha256(path: Path = SPLIT_MANIFEST_PATH) -> str:
    """Compute SHA-256 hex digest of a split manifest file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_split_manifest(
    manifest_df: pd.DataFrame,
    path: Path = SPLIT_MANIFEST_PATH,
    overwrite: bool = False,
    expect_full_subset: bool = True,
) -> Path:
    """Deterministically serialize and protect the locked split manifest CSV."""
    validate_split_manifest(manifest_df, expect_full_subset=expect_full_subset)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csv_payload = manifest_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if out_path.is_file() and not overwrite:
        existing_bytes = out_path.read_bytes()
        if existing_bytes == csv_payload:
            return out_path
        raise FileExistsError(
            f"Refusing to overwrite existing locked split manifest with different contents: "
            f"{out_path}. Pass overwrite=True only if intentionally regenerating."
        )

    out_path.write_bytes(csv_payload)
    return out_path


def load_split_manifest(
    path: Path = SPLIT_MANIFEST_PATH,
    leafsnap_root: Path | None = None,
    verify_files: bool = False,
    expect_full_subset: bool = True,
) -> pd.DataFrame:
    """Load split_manifest.csv, enforce all 10 invariants, and optionally attach confined paths."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run scripts/make_splits.py first."
        )

    df = pd.read_csv(
        manifest_path,
        dtype={
            "file_id": int,
            "genus": str,
            "species": str,
            "tree_id": str,
            "leaf_id": str,
            "shot_str": str,
            "shot_num": int,
            "lighting_hint": str,
            "batch_prefix": str,
            "split": str,
            "cv_fold": int,
            "cross_tree_fold": int,
            "image_rel_path": str,
            "segmented_rel_path": str,
        },
    )
    validate_split_manifest(df, expect_full_subset=expect_full_subset)

    if leafsnap_root is not None:
        root_resolved = Path(leafsnap_root).resolve()
        img_abs = [str(_resolve_confined_path(root_resolved, p)) for p in df["image_rel_path"]]
        seg_abs = [
            str(_resolve_confined_path(root_resolved, p)) for p in df["segmented_rel_path"]
        ]
        if verify_files:
            for p in img_abs:
                if not Path(p).is_file():
                    raise FileNotFoundError(f"Missing image referenced in manifest: {p}")
            for p in seg_abs:
                if not Path(p).is_file():
                    raise FileNotFoundError(f"Missing official mask referenced in manifest: {p}")
        df = df.copy()
        df["image_abs_path"] = img_abs
        df["segmented_abs_path"] = seg_abs

    return df


def get_train_df(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of the train partition (split == 'train')."""
    return manifest_df.loc[manifest_df["split"] == "train"].reset_index(drop=True).copy()


def get_locked_test_df(
    manifest_df: pd.DataFrame,
    *,
    allow_locked_test: bool = False,
) -> pd.DataFrame:
    """Return the locked test partition only when explicitly authorized.

    Prevents training, CV, ablation, or hyperparameter-tuning scripts from
    accidentally accessing the locked test set (GEMINI.md anti-leakage protocol).
    """
    if not allow_locked_test:
        raise PermissionError(
            "Access to the locked test partition is blocked by default. "
            "Pass allow_locked_test=True strictly during final Phase-4 test evaluation."
        )
    return manifest_df.loc[manifest_df["split"] == "test"].reset_index(drop=True).copy()


def iter_leaf_cv_splits(
    train_df: pd.DataFrame,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_id, train_pos, val_pos) from frozen leaf_id-grouped cv_fold."""
    if (train_df["split"] != "train").any():
        raise PermissionError("iter_leaf_cv_splits received non-train rows (locked test leaked!).")
    folds = sorted(int(f) for f in train_df["cv_fold"].unique() if int(f) >= 0)
    fold_arr = train_df["cv_fold"].to_numpy()
    leaf_arr = train_df["leaf_id"].to_numpy()
    for fold_id in folds:
        va_pos = np.flatnonzero(fold_arr == fold_id)
        tr_pos = np.flatnonzero(fold_arr != fold_id)
        if set(leaf_arr[tr_pos].tolist()) & set(leaf_arr[va_pos].tolist()):
            raise AssertionError(f"leaf_id leakage detected in cv_fold {fold_id}!")
        yield fold_id, tr_pos, va_pos


def iter_cross_tree_cv_splits(
    train_df: pd.DataFrame,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_id, train_pos, val_pos) from frozen tree_id-grouped cross_tree_fold.

    Automatically restricts to eligible multi-tree rows (cross_tree_fold >= 0),
    excluding single-tree Acer ginnala while returning positional indices into ``train_df``.
    """
    if (train_df["split"] != "train").any():
        raise PermissionError(
            "iter_cross_tree_cv_splits received non-train rows (locked test leaked!)."
        )
    ct_arr = train_df["cross_tree_fold"].to_numpy()
    tree_arr = train_df["tree_id"].to_numpy()
    eligible_mask = ct_arr >= 0
    folds = sorted(int(f) for f in np.unique(ct_arr[eligible_mask]))
    for fold_id in folds:
        va_pos = np.flatnonzero(eligible_mask & (ct_arr == fold_id))
        tr_pos = np.flatnonzero(eligible_mask & (ct_arr != fold_id))
        if set(tree_arr[tr_pos].tolist()) & set(tree_arr[va_pos].tolist()):
            raise AssertionError(f"tree_id leakage detected in cross_tree_fold {fold_id}!")
        yield fold_id, tr_pos, va_pos
