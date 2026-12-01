# Dataset preparation scripts

These scripts support dataset inspection, taxonomy review, and split-manifest generation. Run them from the project root unless the script resolves paths relative to its own location.

## Included scripts

| Script | Purpose | Inputs | Output |
|---|---|---|---|
| `build_class_mapping.py` | Builds a provisional TACO category-to-material taxonomy and handling/readiness notes | `data/raw/taco/TACO/data/annotations.json` | `data/manifests/taco_master_taxonomy.csv` |
| `make_taco_review_sheet.py` | Creates a visual contact sheet using one annotated example per TACO category | TACO annotations and source images | `results/taco_category_review.jpg` |
| `make_synthetic_split.py` | Checks image/label pairing and creates a seeded 70/15/15 split for SynWasteNet | `data/raw/synthetic_outdoor_waste/SynWasteNet/images` and `labels` | `verified_splits/` plus `split_manifest.csv` |
| `make_trashnet_split.py` | Excludes flagged duplicate-conflict paths and creates a seeded per-class 70/15/15 manifest | `data/manifests/trashnet_inventory.csv` and `trashnet_duplicate_conflicts.csv` | `data/manifests/trashnet_split.csv` |

## Example commands

From the project root:

```powershell
py -3.14 .\data_preparation\build_class_mapping.py
py -3.14 .\data_preparation\make_taco_review_sheet.py
py -3.14 .\data_preparation\make_synthetic_split.py
py -3.14 .\data_preparation\make_trashnet_split.py
```

Each script requires its source dataset and any listed manifests to exist locally. The scripts do not download datasets.

## Interpretation and limitations

- The TACO material mappings are explicitly provisional visual-material suggestions, not verified material composition or final recycling policy.
- The TACO review sheet selects the first annotation found for each category. It is a quick review aid, not a complete annotation audit or a statistically representative sample.
- The SynWasteNet split is a deterministic random image-level split using seed 42. It verifies matching image/label counts but does not group related scenes or near-duplicates before splitting. Check for source/scene leakage before treating the test split as independent.
- The TrashNet split expects pre-existing inventory and duplicate-conflict manifests, and explicitly expects six flagged paths. Those manifests are not included here. The script creates a split manifest; it does not copy or move the images.
- The uploaded scripts cover only part of the project's data workflow. They do not include the complete TACO-to-YOLO conversion, CLICK/SynWasteNet combination, or RecyBat24/SWiM3 hard-negative dataset builders. Those scripts should be added when available and reviewed against the final dataset lineage.

Dataset images, generated split folders, manifests containing local file paths, and model checkpoints are not included in this repository. Review [DATASETS.md](../DATASETS.md) before redistributing any source or derived data.
