"""Smoke tests verifying project configuration and read-only Leafsnap metadata."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_LEAFSNAP_ROOT,
    EXPECTED_LAB_IMAGE_COUNT,
    EXPECTED_SPECIES_COUNT,
    EXPECTED_UNIQUE_LEAF_COUNT,
    RANDOM_STATE,
    SELECTED_GENERA,
)


def test_core_constants() -> None:
    assert RANDOM_STATE == 42
    assert SELECTED_GENERA == ("Acer", "Betula", "Prunus", "Ulmus", "Tilia")
    assert len(SELECTED_GENERA) == 5


def test_local_leafsnap_subset_inventory() -> None:
    index_file = DEFAULT_LEAFSNAP_ROOT / "leafsnap-dataset-images.txt"
    if not index_file.is_file():
        pytest.skip(f"Local Leafsnap dataset not present at {DEFAULT_LEAFSNAP_ROOT}")

    species_set: set[str] = set()
    leaf_ids: set[str] = set()
    image_count = 0

    with index_file.open(encoding="utf-8", errors="replace") as handle:
        next(handle)  # skip header
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 5 or parts[4] != "lab":
                continue
            species = parts[3]
            genus = species.split()[0]
            if genus not in SELECTED_GENERA:
                continue
            image_count += 1
            species_set.add(species)
            stem = os.path.splitext(os.path.basename(parts[1]))[0]
            stem_parts = stem.split("-")
            leaf_id = "-".join(stem_parts[:2]) if len(stem_parts) >= 2 else stem
            leaf_ids.add(leaf_id)

    assert len(species_set) == EXPECTED_SPECIES_COUNT
    assert image_count == EXPECTED_LAB_IMAGE_COUNT
    assert len(leaf_ids) == EXPECTED_UNIQUE_LEAF_COUNT
