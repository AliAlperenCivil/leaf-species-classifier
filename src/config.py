"""Project-wide constants and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

RANDOM_STATE: int = 42

SELECTED_GENERA: tuple[str, ...] = (
    "Acer",
    "Betula",
    "Prunus",
    "Ulmus",
    "Tilia",
)

EXPECTED_SPECIES_COUNT: int = 33
EXPECTED_LAB_IMAGE_COUNT: int = 4427
EXPECTED_UNIQUE_LEAF_COUNT: int = 1104

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = REPO_ROOT.parent

DEFAULT_LEAFSNAP_ROOT: Path = Path(
    os.environ.get(
        "LEAFSNAP_ROOT",
        str(WORKSPACE_ROOT / "data" / "leafsnap" / "leafsnap-dataset"),
    )
)

PROCESSED_DATA_DIR: Path = REPO_ROOT / "data" / "processed"
SPLIT_MANIFEST_PATH: Path = PROCESSED_DATA_DIR / "split_manifest.csv"
FEATURES_CACHE_PATH: Path = PROCESSED_DATA_DIR / "leaf_features.npz"
MODELS_DIR: Path = REPO_ROOT / "models"
MODEL_CARD_PATH: Path = MODELS_DIR / "model_card.json"
CHAMPION_MODEL_FILENAME: str = "hierarchical_champion.joblib"
FLAT_BASELINE_FILENAME: str = "flat_baseline.joblib"
COLORFREE_MODEL_FILENAME: str = "hierarchical_colorfree_smt96.joblib"
REPORTS_FIGURES_DIR: Path = REPO_ROOT / "reports" / "figures"
REPORTS_TABLES_DIR: Path = REPO_ROOT / "reports" / "tables"

LEAFSNAP_INDEX_FILENAME: str = "leafsnap-dataset-images.txt"
REPORT_FIGURE_DPI: int = 300
