# Dataset sources, training use, and redistribution notes

This document records the current understanding of the datasets used or collected for the Smart Trashcan AI project. It is a project-maintenance record, not legal advice. Confirm the license and source-image terms from the original provider before redistributing any dataset, annotations, derivatives, or trained weights.

## Current final-model training data

| Model | Training data recorded for the final run | Notes |
|---|---|---|
| General waste detector | SynWasteNet verified split | Initialized from `yolo26n.pt`; 100 epochs; 640px; batch 8 |
| Battery confirmation detector | Corrected RecyBat24/SWiM3 hard-negative dataset | Fine-tuned from the preceding RecyBat24/SWiM3 hard-negative checkpoint; 100 additional epochs; 640px; batch 8; classes: cylindric, pouch, prismatic |

Other datasets exist in the local project inventory and may have been used for experiments, evaluation, or dataset preparation. Do not describe them as part of the final model's training set unless the corresponding run configuration and data lineage confirm that use.

## Source inventory and review status

| Dataset | Source / citation | Current local project notes | Redistribution status |
|---|---|---|---|
| SynWasteNet | Mendeley Data, Version 2, DOI: [10.17632/2x69gjbcz6.2](https://doi.org/10.17632/2x69gjbcz6.2) | Used for the final general detector's verified training split. The dataset listing indicates CC BY 4.0. | Review attribution and underlying source-image provenance before sharing images, derivatives, or model weights. |
| RecyBat24 | Scientific Data article, DOI: [10.1038/s41597-025-05211-5](https://doi.org/10.1038/s41597-025-05211-5); Zenodo record 15490523 | Used in the battery detector's training lineage, including corrected hard-negative preparation with SWiM3 material. | The dataset is recorded as CC BY-NC-ND 4.0. Do not redistribute modified/converted derivatives without explicit permission. Review model-weight redistribution separately. |
| SWiM3 | Ahmed, M. B., Razzaq, J., & Razeen, S. (2025), “SWiM3: Solid Waste Mapping Dataset,” 2025 5th ICoDT2, DOI: [10.1109/ICoDT269104.2025.11360732](https://doi.org/10.1109/ICoDT269104.2025.11360732); [project repository](https://github.com/Burhan-Ahmed/SWiM3-Dataset) | Used in the battery hard-negative training lineage. The local README refers to research and educational use, but a separate license file was not present in the inspected local copy. | Hold images and derived data out of public redistribution until the applicable terms are confirmed with the authors/provider. |
| TACO | Proença & Simões (2020), [TACO repository](https://github.com/pedropro/TACO) | Local copy contains images and annotations; converted TACO data was also used in experiments. The annotation terms and individual image terms must be distinguished. | Do not redistribute the image collection until individual image terms are checked. Annotation licensing does not automatically grant rights to every Flickr image. |
| CLICK Trash V2 | Mendeley Data, DOI: [10.17632/htcvvz6fm2.2](https://doi.org/10.17632/htcvvz6fm2.2) | Present in the local raw-data inventory and used in supplemental/combined dataset experiments. | Listing indicates CC BY 4.0; retain attribution and verify source and derivative terms before redistribution. |
| Roboflow Waste V1 | ProjectVerba Roboflow dataset export; local export includes a README with CC BY 4.0 information | Present in the local raw-data inventory. Its contribution to the final deployed model is not established in the final run configuration. | Verify the original project page, attribution, and source-image provenance before redistribution. |
| TrashNet | Thung & Yang (2016), [original repository](https://github.com/garythung/trashnet) | Present in the local raw-data inventory. Its contribution to the final deployed model is not established in the final run configuration. | Retain original attribution and license notice; independently verify image rights before republishing the images. |

## Local inventory

The local project inventory includes these raw-data folders:

- `click_trash_v2`
- `recybat24`
- `roboflow_waste_v1`
- `swim3`
- `synthetic_outdoor_waste`
- `taco`
- `trashnet`

Processed folders include combined and converted YOLO datasets, as well as RecyBat24 hard-negative variants. Several processed folders reuse source images, so their file counts and sizes overlap and must not be added together as if they were unique data.

The local `data/manifests/dataset_sources.csv` currently documents only part of the source inventory. Update that manifest as each provider's exact version, citation, license, and local usage are verified.

## Publishing policy for this repository

- Keep raw and processed dataset archives out of the Git repository.
- Do not upload the local real-world battery test images until their contents, permissions, and metadata have been reviewed.
- Do not publish RecyBat24-derived modified datasets or SWiM3-derived data while redistribution permission remains unresolved.
- Review the rights to trained model weights independently; a dataset license does not automatically settle every question about distributing a model trained on that data.
- Prefer linking to original dataset providers and recording reproducible download/preparation instructions over mirroring third-party datasets.
- Preserve attribution, license files, and dataset version information for any data that is later approved for sharing.

## Before any public dataset release

1. Confirm the exact provider/version and license for each source.
2. Review source-image terms separately from annotation or repository-code licenses.
3. Document which sources contribute to each training run and checkpoint.
4. Inspect real-world test images for people, identifying details, embedded metadata, and collection permissions.
5. Obtain permission where terms are missing, ambiguous, or restrictive.
6. Publish only the specific files and derivatives that have been cleared for redistribution.
