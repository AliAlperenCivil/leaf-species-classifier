# Dataset Setup (Leafsnap)

Raw images and archives are intentionally excluded from this Git repository to keep version control lightweight and clean.

## Source & Citation

- **Dataset:** Leafsnap Dataset (Columbia University, University of Maryland, Smithsonian Institution)
- **Paper:** Neeraj Kumar, Peter N. Belhumeur, Arijit Biswas, David W. Jacobs, W. John Kress, Ida Lopez, João V. B. Soares, *"Leafsnap: A Computer Vision System for Automatic Plant Species Identification,"* ECCV 2012.
- **Public Mirror:** Kaggle `xhlulu/leafsnap-dataset` (~840 MB archive containing 23,147 `lab` and 7,719 `field` leaf images with official segmentations and `leafsnap-dataset-images.txt`).

## Expected Local Location

Place the extracted archive outside the Git repository at:

```text
../data/leafsnap/leafsnap-dataset/
├── leafsnap-dataset-images.txt
├── leafsnap-dataset-readme.txt
└── dataset/
    ├── images/lab/...
    └── segmented/lab/...
```

You can override this path via the `LEAFSNAP_ROOT` environment variable.

## Selected 5-Genus Subset (`lab` Source Only)

| Genus | Species | `lab` Images | Unique Physical Leaves (`leaf_id`) | Min Leaves / Species |
| :--- | ---: | ---: | ---: | ---: |
| `Acer` | 11 | 1,543 | 385 | 20 |
| `Betula` | 5 | 600 | 150 | 30 |
| `Prunus` | 7 | 848 | 210 | 30 |
| `Ulmus` | 6 | 932 | 233 | 26 |
| `Tilia` | 4 | 504 | 126 | 30 |
| **Total** | **33** | **4,427** | **1,104** | **20** |

> **Note on Grouping:** Each physical leaf (`leaf_id`, e.g., `ny1079-01`) has ~4 scans (`-1` to `-4`). All train/test and cross-validation splits are strictly grouped by `leaf_id` and recorded in `data/processed/split_manifest.csv`.
