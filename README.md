# leaf-species-classifier

Two-stage hierarchical **classical machine learning** pipeline for fine-grained plant species classification (distinguishing sibling species within the same genus) from leaf photographs using the Leafsnap `lab` dataset.

> **Paradigm Lock:** Strictly classical computer vision (`OpenCV`, `scikit-image`) and classical tabular machine learning (`scikit-learn`, `LightGBM`, `XGBoost`). **No deep learning** (no CNNs, ViTs, PyTorch, TensorFlow, or pretrained deep feature extractors).

---

## Key Results Summary (Verified One-Time Locked Test & Train CV)

All metrics below are generated reproducibly by scripts into [`reports/tables/`](reports/tables/) and [`models/model_card.json`](models/model_card.json) under strict `leaf_id`-grouped splitting (`train ∩ test leaf_id = 0`, 33 species, 5 genera):

| Frozen Model Variant (`soft_vote_classical`) | Stage-1 Genus F1 | Stage-2 Oracle F1 | Locked Test Image F1 (`n=888`) | Image Top-1 | Image Top-3 | LogLoss / ECE | Locked Test Leaf F1 (`n=221`) | Leaf Top-1 | Train 5-Fold OOF F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2-Stage Hierarchical Soft (`all_features`, 112)** | **0.9768** | **0.9639** | **0.9487** | **95.27%** | **98.99%** | **0.1906 / 0.0627** | **0.9795** | **98.19%** | 0.9515 |
| Matched Flat 33-Class Baseline (`all_features`, 112) | — | — | 0.9358 | 93.92% | 98.87% | 0.2618 / 0.1036 | 0.9654 | 96.83% | 0.9487 |
| Best Single Family: `svm_rbf_tuned` Hier-Soft (112) | 0.9799 | 0.9638 | 0.9502 | 95.27% | 98.54% | 0.3268 / 0.1253 | 0.9716 | 97.29% | 0.9447 |
| Color-Free Backbone: Hier-Soft (`shape_margin_texture`, 96) | 0.9697 | 0.9318 | 0.9156 | 92.23% | 98.76% | 0.3001 / 0.0736 | 0.9455 | 95.02% | 0.9208 |
| Color-Free Flat 33-Class Baseline (96) | — | — | 0.9024 | 90.77% | 97.75% | 0.3906 / 0.1067 | 0.9245 | 93.67% | 0.9167 |

**Headline Findings:**
- **Stage-0 Forensic Data Audit:** 55.1% of official Leafsnap `segmented/lab/` masks are corrupted or empty (30.9% capture only the KODAK calibration chart, 20.8% are blank all-zero PNGs, 3.4% are fragmented vein skeletons). Training a classifier on the calibration chart strip alone (without seeing a single leaf pixel) reached **0.8760 Species Macro-F1 (98.81% Top-3)** due to batch/session shortcuts — proving why strict mask-isolated classical feature extraction is mandatory.
- **Classical OpenCV Segmentation (`src/features/segmentation.py`):** 100.00% non-empty leaf recovery across all 4,427 images, **100.00% calibration chart removal**, and **0.9351 median `blade_mask` IoU** (`0.9665` Dice) against the 1,988 verified clean official reference masks.
- **Zero Training–Serving Skew (`tests/test_parity.py`):** Exact `max_abs_diff == 0.0` between cached `float64` features, CLI file paths, and Streamlit uploaded bytes, and exact `max_abs_diff == 0.0` against wild random background corruption outside `full_leaf_mask`.
- **Cross-Tree (`tree_id` 2-Fold) Generalization (`reports/tables/stage3_crosstree_sensitivity.md`):** On the 32 multi-tree species (`0` `tree_id` overlap, excluding single-tree `Acer ginnala`), the primary 2-stage champion achieved **0.8090 Macro-F1 (93.47% Top-3)** vs. `0.7597` without color (`+0.0493`, Holm–Bonferroni `p = 0.0048`), demonstrating that mask-isolated color descriptors generalize across unseen trees.
- **Train-Derived Confidence Calibration (`τ_train* = 0.620`):** Threshold selected strictly on train 5-fold OOF (`98.05%` accuracy at `92.5%` coverage) transferred directly to the locked test set at **98.29% accuracy (`806/820`) at 92.34% coverage**, while flagging `66.7%` (`28/42`) of all test errors in the low-confidence warning band (`Top-3 = 92.65%`).

---

## Architecture & Anti-Leakage Protocol

- **Target Taxonomy (5 Genera, 33 Species, 4,427 `lab` Images, 1,104 Physical Leaves):** `Acer` (11 species), `Betula` (5), `Prunus` (7), `Ulmus` (6), `Tilia` (4). See [`data/README.md`](data/README.md) for inventory and citation.
- **Locked Splits (`data/processed/split_manifest.csv`):** Deterministic `leaf_id`-grouped 80/20 holdout (`train`: 3,539 images / 883 leaves; locked `test`: 888 images / 221 leaves; `train ∩ test leaf_id = 0`), unified 5-fold `cv_fold`, and 2-fold `tree_id`-grouped `cross_tree_fold`. Locked test access is guarded by `PermissionError` unless `allow_locked_test=True` is explicitly passed in Stage 4.
- **112 Mask-Isolated Classical Features (`src/features/extractors.py`):**
  - `shape` (`26`): compound leaflet topology, petiole ratio, dimensionless region geometry, log Hu moments, flip-invariant PCA width profile, and bilateral asymmetry.
  - `margin` (`44`): canonical-area ($\sqrt{A}=128$) multiscale integral disk curvature (HoCS, Kumar et al. ECCV 2012), Elliptic Fourier harmonic power (EFD), radial FFT, and convexity-defect sinus depths.
  - `texture` (`26`): intra-leaf z-normalized uniform LBP, sentinel-isolated 32-level GLCM (`glcm[1:, 1:]`), multiscale venation ridge energy, structure-tensor anisotropy, and Shannon entropy.
  - `color` (`16`): strictly interior L1 RGB chromaticity, ExG/GRVI, relative CIE Lab chroma/hue, and core-to-margin spatial differential.
- **Two-Stage Hierarchical Classification (`src/models/hierarchical.py`):**
  - Stage 1 predicts $P(\text{genus} \mid x)$ over the 5 genera; Stage 2 dispatches to 5 locally scaled genus specialists predicting $P(\text{species} \mid \text{genus}, x)$, combined via exact probabilistic soft routing $P(s \mid x) = P(g(s) \mid x)\cdot P(s \mid g(s), x)$.
  - Ensemble base (`soft_vote_classical`): `LogisticRegression` + `Shrinkage-LDA` + `leaf_id`-grouped `GroupCalibratedSVC (RBF)` + `LightGBM`.
- **Artifact Integrity (`src/models/artifact_io.py`):** Local `.joblib` binaries (`models/*.joblib`, gitignored) are verified in-memory via `hmac.compare_digest` SHA-256 against [`models/model_card.json`](models/model_card.json) **before** `joblib.load()` deserialization.

---

## Repository Layout

```text
leaf-species-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md                                # Dataset citation, download guide, and class inventory
│   └── processed/
│       └── split_manifest.csv                   # Locked SHA-256 leaf_id/tree_id split manifest (portable POSIX paths)
├── src/
│   ├── config.py                                # Global seed (42), taxonomy, and path constants
│   ├── data/                                    # Read-only dataset indexing & 10-invariant split validation
│   ├── features/                                # Classical OpenCV segmentation & 112 mask-isolated extractors
│   ├── models/                                  # Classical estimators, 2-stage hierarchy & SHA-256 artifact I/O
│   ├── evaluation/                              # 4-metric CV contract, cluster-robust significance, ECE & error slicing
│   └── pipeline/                                # Shared LeafInferenceEngine for CLI and Streamlit demo
├── scripts/
│   ├── stage0_audit.py                          # Stage-0 forensic audit (IoU + background shortcut probe)
│   ├── make_splits.py                           # Stage-1 locked split_manifest.csv & balance reports
│   ├── extract_features.py                      # Stage-2 lossless float64 feature cache & train diagnostics
│   ├── train_and_eval_cv.py                     # Stage-3 train-only CV, ablation, cross-tree & significance tests
│   ├── train_final_and_eval_test.py             # Stage-4 frozen full-train training, model_card & one-time locked test
│   └── predict.py                               # Stage-5 CLI single/batch leaf species predictor
├── app/
│   └── demo_app.py                              # Stage-5 local interactive Streamlit application
├── models/
│   └── model_card.json                          # Tracked portable metadata, SHA-256 digests, thresholds & metrics
├── reports/
│   ├── figures/                                 # Script-generated 300 DPI PNG figures (Stage 0 to Stage 4)
│   └── tables/                                  # Script-generated CSV, Markdown, and LaTeX (.tex) tables
└── tests/                                       # 51 automated tests (anti-leakage, parity, security, CLI & AppTest)
```

---

## Setup & Reproducible Pipeline

1. **Install dependencies** in an isolated virtual environment outside the repository (`../.venv`):
   ```powershell
   python -m venv ..\.venv
   ..\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Download Leafsnap** into `../data/leafsnap/leafsnap-dataset/` (see [`data/README.md`](data/README.md); or set `LEAFSNAP_ROOT`).
3. **Run the full reproducible experiment pipeline (Stages 0 → 4):**
   ```powershell
   $env:PYTHONPATH = (Get-Location).Path
   ..\.venv\Scripts\python.exe scripts\stage0_audit.py --latex
   ..\.venv\Scripts\python.exe scripts\make_splits.py --latex
   ..\.venv\Scripts\python.exe scripts\extract_features.py --latex
   ..\.venv\Scripts\python.exe scripts\train_and_eval_cv.py --latex
   ..\.venv\Scripts\python.exe scripts\train_final_and_eval_test.py --latex --overwrite
   ```
4. **Run the full test suite (anti-leakage, zero-background parity, SHA-256 tamper protection, CLI, and headless Streamlit AppTest):**
   ```powershell
   ..\.venv\Scripts\pytest.exe -v tests
   ```

---

## Inference Usage (CLI & Local Streamlit Demo)

### CLI Prediction (`scripts/predict.py`)
```powershell
..\.venv\Scripts\python.exe scripts\predict.py path\to\leaf.jpg --top-k 3
..\.venv\Scripts\python.exe scripts\predict.py path\to\leaf.jpg --json --save-overlay-dir out_overlays\
..\.venv\Scripts\python.exe scripts\predict.py path\to\leaf.jpg --artifact-key colorfree_hierarchical --routing soft
```

### Local Interactive Streamlit App (`app/demo_app.py`)
```powershell
..\.venv\Scripts\streamlit.exe run app\demo_app.py
```
The demo provides 3 explainability views: (1) Stage-1 genus → Stage-2 specialist → Top-K probabilities with live `Soft`/`Hard` routing toggle and train-calibrated low-confidence alerts (`τ* = 0.620`), (2) 3-panel OpenCV leaf segmentation & calibration chart suppression proof, and (3) interpretable morphological descriptors + SHA-256 verified model card metadata.

---

## Visual Highlights

- Stage-0 Audit & Shortcut Probe: [`stage0_official_vs_opencv_audit.png`](reports/figures/stage0_official_vs_opencv_audit.png), [`stage0_background_shortcut_probe.png`](reports/figures/stage0_background_shortcut_probe.png)
- Stage-3 Train CV, Ablation & Cross-Tree Generalization: [`stage3_flat_vs_hierarchical_cv.png`](reports/figures/stage3_flat_vs_hierarchical_cv.png), [`stage3_ablation_and_crosstree.png`](reports/figures/stage3_ablation_and_crosstree.png)
- Stage-4 One-Time Locked Test & Error Analysis: [`stage4_locked_test_comparison.png`](reports/figures/stage4_locked_test_comparison.png), [`stage4_species_confusion_matrix.png`](reports/figures/stage4_species_confusion_matrix.png), [`stage4_error_and_calibration_analysis.png`](reports/figures/stage4_error_and_calibration_analysis.png)
