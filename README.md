# leaf-species-classifier

Two-stage hierarchical **classical machine learning** pipeline for fine-grained plant species classification (same genus, different species) from leaf images using the Leafsnap `lab` dataset.

## Scope & Architecture

- **Paradigm:** Strictly classical computer vision (OpenCV / `scikit-image`) + classical machine learning (`scikit-learn`, `XGBoost`, `LightGBM`) — **no deep learning**.
- **Target Taxonomy (5 Genera, 33 Species, 4,427 `lab` Images, 1,104 Unique Physical Leaves):**
  - `Acer` (11 species), `Betula` (5), `Prunus` (7), `Ulmus` (6), `Tilia` (4).
- **Two-Stage Hierarchical Pipeline:**
  1. **Segmentation (`src/features/segmentation.py`):** Classical OpenCV leaf segmentation used identically during training and inference (zero training–serving skew); official Leafsnap `segmented/` masks are reserved strictly for Stage-0 IoU validation.
  2. **Feature Extraction (`src/features/extractors.py`):** Mask-constrained morphological shape, contour/margin, texture, and color descriptors.
  3. **Stage 1 (Genus Classifier):** Predicts one of the 5 plant genera.
  4. **Stage 2 (Genus-Specific Species Classifier):** Dispatches to the specialist classifier for fine-grained species identification within the predicted genus.
- **Anti-Leakage Protocol:** Specimen-grouped (`leaf_id`) stratified splits and cross-validation (`StratifiedGroupKFold` / `GroupShuffleSplit`), strict train-only CV/tuning, and flat 33-class baseline benchmarking.

## Repository Layout

```text
leaf-species-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md                  # Dataset citation, download instructions, and class inventory
│   └── processed/                 # Tracks split_manifest.csv (raw images remain outside the repo)
├── src/
│   ├── config.py                  # Global constants (seed, genera, default paths)
│   ├── data/                      # Dataset indexing and group-aware splitting
│   ├── features/                  # Classical OpenCV segmentation & feature extractors
│   ├── models/                    # Flat baseline & two-stage hierarchical models
│   ├── evaluation/                # Metrics, significance tests, and report table/figure export
│   └── pipeline/                  # Shared inference layer for CLI and Streamlit demo
├── scripts/                       # Reproducible CLI scripts (audit, split, train, eval, predict)
├── app/                           # Local Streamlit demo application
├── models/                        # Tracks model_card.json (binary weights ignored)
├── reports/
│   ├── figures/                   # Script-generated 300 DPI plots
│   └── tables/                    # Script-generated CSV / Markdown (/ LaTeX) metric tables
└── tests/                         # Config, anti-leakage, determinism, and parity tests
```

## Setup

1. Create and activate the isolated virtual environment outside the repository (`../.venv`):
   ```powershell
   python -m venv ..\.venv
   ..\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Download and extract the Leafsnap dataset into `../data/leafsnap/leafsnap-dataset/` (see [`data/README.md`](data/README.md)).
3. Run the test suite:
   ```powershell
   ..\.venv\Scripts\pytest.exe -v tests
   ```
