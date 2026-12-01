# Training scripts

These scripts record the training runs and experiments used during development. Run them from the project root, not from inside this directory.

## Final application checkpoints

The Streamlit application currently references:

- General waste detector: `training_runs/synwastenet_baseline_100ep/weights/best.pt`
- Battery confirmation detector: `training_runs/recybat24_experiment6_corrected_100ep/weights/best.pt`

### General waste model

Run:

```powershell
py -3.14 .\training_scripts\train_synwastenet.py
```

This initializes YOLO26n and trains for 100 epochs using the SynWasteNet verified split at 640px and batch size 8.

### Battery model training lineage

The final Experiment 6 checkpoint is produced by a sequence of fine-tuning runs. The scripts expect each preceding run's `best.pt` checkpoint to exist:

1. `train_recybat24.py` — initializes YOLO26n on `recybat24_yolo`.
2. `train_recybat24_hardnegatives.py` — fine-tunes from the first RecyBat24 checkpoint using the hard-negative dataset.
3. `train_recybat24_swim3_hardnegatives.py` — fine-tunes from the previous checkpoint using the RecyBat24/SWiM3 hard-negative dataset.
4. `train_recybat24_experiment6.py` — fine-tunes from the preceding SWiM3 hard-negative checkpoint using the corrected dataset; this creates the final application battery checkpoint.

Each run uses 100 epochs, 640px image size, batch size 8, and GPU device 0 as specified in the scripts.

Run the sequence in order:

```powershell
py -3.14 .\training_scripts\train_recybat24.py
py -3.14 .\training_scripts\train_recybat24_hardnegatives.py
py -3.14 .\training_scripts\train_recybat24_swim3_hardnegatives.py
py -3.14 .\training_scripts\train_recybat24_experiment6.py
```

## Experiment

`experiments/train_synwastenet_taco.py` records a separate SynWasteNet + TACO combined-dataset experiment. It is not the general model checkpoint currently referenced by the application.

## Environment and path notes

- Install a compatible PyTorch/Torchvision build and Ultralytics before training.
- The scripts use local dataset YAML paths and, in several cases, an absolute Windows output path: `C:/School/AI/Automated_Trashcan/training_runs`.
- They assume the datasets and preceding checkpoints are already present in the expected project structure.
- Dataset files and model checkpoints are intentionally not stored in this Git repository. See [DATASETS.md](../DATASETS.md) for source and redistribution notes.
- These scripts document the recorded runs; they have not been rewritten as portable command-line tools. Adjust local paths only in your own working copy if your project directory differs.
