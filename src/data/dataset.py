"""Read-only Leafsnap metadata indexing, specimen parsing, and inventory checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import (
    DEFAULT_LEAFSNAP_ROOT,
    EXPECTED_LAB_IMAGE_COUNT,
    EXPECTED_SPECIES_COUNT,
    EXPECTED_UNIQUE_LEAF_COUNT,
    LEAFSNAP_INDEX_FILENAME,
    SELECTED_GENERA,
)

_BATCH_PREFIX_RE = re.compile(r"^([a-zA-Z]+)")


def parse_specimen_stem(stem: str) -> dict[str, object]:
    """Parse Leafsnap filename stem into tree_id, leaf_id, shot info, and batch prefix.

    Handles both standard 3-part stems (e.g. ``ny1079-01-1``) and 4-part stems
    (e.g. ``pi0030-04-3-0``) consistently.
    """
    parts = stem.split("-")
    if len(parts) < 3:
        raise ValueError(f"Unexpected Leafsnap filename stem format: {stem!r}")

    tree_id = parts[0]
    leaf_id = "-".join(parts[:2])
    shot_str = "-".join(parts[2:])

    prefix_match = _BATCH_PREFIX_RE.match(tree_id)
    if prefix_match is None:
        raise ValueError(f"Could not extract institution batch prefix from {stem!r}")
    batch_prefix = prefix_match.group(1).lower()

    try:
        shot_num = int(parts[2])
    except ValueError as exc:
        raise ValueError(f"Could not parse shot number from {stem!r}") from exc

    lighting_hint = "frontlit" if shot_num in (1, 2) else "backlit"
    return {
        "tree_id": tree_id,
        "leaf_id": leaf_id,
        "shot_str": shot_str,
        "shot_num": shot_num,
        "is_four_part_stem": len(parts) > 3,
        "batch_prefix": batch_prefix,
        "lighting_hint": lighting_hint,
    }


def _resolve_confined_path(root_resolved: Path, relative_path: str) -> Path:
    """Resolve a dataset-relative path and enforce containment within root."""
    candidate = (root_resolved / relative_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(
            f"Path traversal detected outside dataset root: {relative_path!r}"
        )
    return candidate


def load_leafsnap_subset(
    leafsnap_root: Path = DEFAULT_LEAFSNAP_ROOT,
    genera: Iterable[str] = SELECTED_GENERA,
    source: str = "lab",
    verify_files: bool = True,
    verify_expected_counts: bool = True,
) -> pd.DataFrame:
    """Load and validate the selected Leafsnap subset metadata in read-only mode."""
    root_resolved = Path(leafsnap_root).resolve()
    index_path = root_resolved / LEAFSNAP_INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Leafsnap metadata index not found at {index_path}. "
            "Verify LEAFSNAP_ROOT or local dataset extraction."
        )

    allowed_genera = tuple(genera)
    allowed_set = set(allowed_genera)

    records: list[dict[str, object]] = []
    with index_path.open(encoding="utf-8", errors="replace") as handle:
        header = handle.readline().strip().split("\t")
        expected_header = ["file_id", "image_path", "segmented_path", "species", "source"]
        if header[:5] != expected_header:
            raise ValueError(
                f"Unexpected Leafsnap index header: {header!r} (expected {expected_header!r})"
            )

        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 5 or parts[4] != source:
                continue

            species = parts[3].strip()
            genus = species.split()[0]
            if genus not in allowed_set:
                continue

            image_rel = parts[1].strip()
            segmented_rel = parts[2].strip()
            image_abs = _resolve_confined_path(root_resolved, image_rel)
            segmented_abs = _resolve_confined_path(root_resolved, segmented_rel)

            if verify_files:
                if not image_abs.is_file():
                    raise FileNotFoundError(f"Missing raw image: {image_abs}")
                if not segmented_abs.is_file():
                    raise FileNotFoundError(f"Missing official mask: {segmented_abs}")

            stem = Path(image_rel).stem
            parsed = parse_specimen_stem(stem)
            records.append(
                {
                    "file_id": int(parts[0]),
                    "genus": genus,
                    "species": species,
                    "source": parts[4].strip(),
                    "stem": stem,
                    **parsed,
                    "image_rel_path": image_rel,
                    "segmented_rel_path": segmented_rel,
                    "image_abs_path": str(image_abs),
                    "segmented_abs_path": str(segmented_abs),
                }
            )

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError(
            f"No Leafsnap records matched source={source!r} and genera={allowed_genera!r}."
        )

    df = df.sort_values(["genus", "species", "leaf_id", "shot_str", "file_id"]).reset_index(
        drop=True
    )

    # Anti-leakage grouping invariant: no leaf_id or tree_id may span multiple species.
    leaf_species_counts = df.groupby("leaf_id")["species"].nunique()
    if int((leaf_species_counts > 1).sum()) > 0:
        raise ValueError("Integrity failure: one or more leaf_id values span multiple species.")

    tree_species_counts = df.groupby("tree_id")["species"].nunique()
    if int((tree_species_counts > 1).sum()) > 0:
        raise ValueError("Integrity failure: one or more tree_id values span multiple species.")

    if verify_expected_counts and source == "lab" and allowed_set == set(SELECTED_GENERA):
        if len(df) != EXPECTED_LAB_IMAGE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_LAB_IMAGE_COUNT} lab images, found {len(df)}."
            )
        if df["species"].nunique() != EXPECTED_SPECIES_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_SPECIES_COUNT} species, found {df['species'].nunique()}."
            )
        if df["leaf_id"].nunique() != EXPECTED_UNIQUE_LEAF_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_UNIQUE_LEAF_COUNT} unique leaves, "
                f"found {df['leaf_id'].nunique()}."
            )

    return df


def summarize_inventory(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (genus_summary_df, species_summary_df) for Stage-0 inventory auditing."""
    species_rows: list[dict[str, object]] = []
    for (genus, species), grp in df.groupby(["genus", "species"], sort=True):
        batch_counts = grp["batch_prefix"].value_counts()
        unique_trees = int(grp["tree_id"].nunique())
        unique_leaves = int(grp["leaf_id"].nunique())
        species_rows.append(
            {
                "genus": genus,
                "species": species,
                "n_images": int(len(grp)),
                "n_unique_leaves": unique_leaves,
                "n_unique_trees": unique_trees,
                "avg_shots_per_leaf": float(len(grp) / unique_leaves),
                "n_four_part_stems": int(grp["is_four_part_stem"].sum()),
                "n_ny": int(batch_counts.get("ny", 0)),
                "n_pi": int(batch_counts.get("pi", 0)),
                "n_wb": int(batch_counts.get("wb", 0)),
                "single_tree_warning": unique_trees < 2,
            }
        )
    species_df = pd.DataFrame(species_rows)

    genus_rows: list[dict[str, object]] = []
    for genus in SELECTED_GENERA:
        g_sp = species_df[species_df["genus"] == genus]
        g_raw = df[df["genus"] == genus]
        if g_raw.empty:
            continue
        batch_counts = g_raw["batch_prefix"].value_counts()
        genus_rows.append(
            {
                "genus": genus,
                "n_species": int(len(g_sp)),
                "n_images": int(len(g_raw)),
                "n_unique_leaves": int(g_raw["leaf_id"].nunique()),
                "n_unique_trees": int(g_raw["tree_id"].nunique()),
                "min_leaves_per_species": int(g_sp["n_unique_leaves"].min()),
                "min_trees_per_species": int(g_sp["n_unique_trees"].min()),
                "n_single_tree_species": int(g_sp["single_tree_warning"].sum()),
                "n_ny": int(batch_counts.get("ny", 0)),
                "n_pi": int(batch_counts.get("pi", 0)),
                "n_wb": int(batch_counts.get("wb", 0)),
            }
        )

    # Append total summary row for direct inclusion in reports.
    total_batch = df["batch_prefix"].value_counts()
    genus_rows.append(
        {
            "genus": "TOTAL",
            "n_species": int(species_df["species"].nunique()),
            "n_images": int(len(df)),
            "n_unique_leaves": int(df["leaf_id"].nunique()),
            "n_unique_trees": int(df["tree_id"].nunique()),
            "min_leaves_per_species": int(species_df["n_unique_leaves"].min()),
            "min_trees_per_species": int(species_df["n_unique_trees"].min()),
            "n_single_tree_species": int(species_df["single_tree_warning"].sum()),
            "n_ny": int(total_batch.get("ny", 0)),
            "n_pi": int(total_batch.get("pi", 0)),
            "n_wb": int(total_batch.get("wb", 0)),
        }
    )
    genus_df = pd.DataFrame(genus_rows)
    return genus_df, species_df
