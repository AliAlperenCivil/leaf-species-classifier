"""Unit tests for read-only Leafsnap metadata indexing and specimen grouping."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_LEAFSNAP_ROOT, EXPECTED_LAB_IMAGE_COUNT  # noqa: E402
from src.data.dataset import (  # noqa: E402
    _resolve_confined_path,
    load_leafsnap_subset,
    parse_specimen_stem,
    summarize_inventory,
)


def test_parse_specimen_stem_three_and_four_parts() -> None:
    std = parse_specimen_stem("ny1079-01-2")
    assert std["tree_id"] == "ny1079"
    assert std["leaf_id"] == "ny1079-01"
    assert std["shot_num"] == 2
    assert std["lighting_hint"] == "frontlit"
    assert std["batch_prefix"] == "ny"
    assert std["is_four_part_stem"] is False

    four_part = parse_specimen_stem("pi0030-04-3-0")
    assert four_part["tree_id"] == "pi0030"
    assert four_part["leaf_id"] == "pi0030-04"
    assert four_part["shot_str"] == "3-0"
    assert four_part["shot_num"] == 3
    assert four_part["lighting_hint"] == "backlit"
    assert four_part["batch_prefix"] == "pi"
    assert four_part["is_four_part_stem"] is True


def test_parse_specimen_stem_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        parse_specimen_stem("invalid_stem")


def test_resolve_confined_path_blocks_traversal(tmp_path: Path) -> None:
    safe = _resolve_confined_path(tmp_path.resolve(), "dataset/images/a.jpg")
    assert safe.is_relative_to(tmp_path.resolve())

    with pytest.raises(ValueError, match="Path traversal"):
        _resolve_confined_path(tmp_path.resolve(), "../outside_secret.txt")


def test_local_dataset_inventory_and_single_tree_warning() -> None:
    if not (DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt").is_file():
        pytest.skip(f"Local Leafsnap dataset not present at {DEFAULT_LEAFSNAP_ROOT}")

    df = load_leafsnap_subset(DEFAULT_LEAFSNAP_ROOT, verify_files=True)
    assert len(df) == EXPECTED_LAB_IMAGE_COUNT
    assert int(df["is_four_part_stem"].sum()) == 22

    genus_df, species_df = summarize_inventory(df)
    assert genus_df.iloc[-1]["genus"] == "TOTAL"
    assert int(genus_df.iloc[-1]["n_images"]) == EXPECTED_LAB_IMAGE_COUNT

    single_tree_species = species_df.loc[species_df["single_tree_warning"], "species"].tolist()
    assert single_tree_species == ["Acer ginnala"]
