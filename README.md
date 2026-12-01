# Smart Trashcan AI

A computer-vision prototype that identifies waste items and recommends a disposal destination, with conservative handling for uncertain detections and battery-related safety cases.

> **Project status:** Ongoing academic project update. This repository documents the current implementation; it is not a claim that the system is production-ready or physically automated.

## What is implemented

The application uses two YOLO object-detection models and a Python decision engine:

1. **General waste detector** identifies waste items using the trained SynWasteNet-based model.
2. **Battery detector** provides a dedicated confirmation step for battery candidates.
3. **Decision engine** combines the detections and confidence/uncertainty rules to select a destination or request manual review.
4. **Streamlit interface** provides the current demonstration application, including live-camera support.

The battery model is used to confirm a battery candidate from the general detector. A battery is routed to Battery Collection only when the dedicated model confirms it. Uncertain or conflicting results go to Manual Review. E-waste is not automatically treated as a battery.

## Disposal destinations

| Destination | Current routing |
|---|---|
| Recycling | Plastic, paper, cardboard, metal, and glass |
| Trash | Organic, e-waste, cloth, and other waste |
| Battery Collection | Batteries confirmed by the dedicated battery detector |
| Manual Review | Uncertain, low-confidence, or conflicting results |

These are the project's current prototype rules. Actual recycling acceptance varies by municipality and facility; the destination mapping must be configured for the location where a real system would operate.

## Model training

The current application references these trained checkpoints:

| Role | Checkpoint |
|---|---|
| General waste | `training_runs/synwastenet_baseline_100ep/weights/best.pt` |
| Battery confirmation | `training_runs/recybat24_experiment6_corrected_100ep/weights/best.pt` |

The general model was initialized from `yolo26n.pt` and trained for 100 epochs at 640px image size, batch size 8, using the SynWasteNet verified split.

The battery model was fine-tuned for a further 100 epochs at 640px image size, batch size 8, using the corrected RecyBat24/SWiM3 hard-negative dataset. Its three classes are `cylindric`, `pouch`, and `prismatic`. The training configuration initializes this run from the preceding SWiM3 hard-negative checkpoint rather than from scratch.

### Validation results recorded for the current runs

The following values are from the final epoch in each run's `results.csv`. They are validation metrics, not guarantees of real-world performance.

| Metric | SynWasteNet general detector | RecyBat24 Experiment 6 battery detector |
|---|---:|---:|
| Precision | 78.69% | 97.02% |
| Recall | 73.60% | 91.96% |
| mAP50 | 79.63% | 93.82% |
| mAP50-95 | 75.09% | 85.03% |

The highest recorded mAP50-95 values in the respective training logs were 75.38% at epoch 87 for SynWasteNet and 88.15% at epoch 3 for RecyBat24 Experiment 6. These are peak logged validation metrics; the table above deliberately reports final-epoch values for a consistent comparison.

The confusion matrices indicate that the general detector has more difficulty with glass and paper than with several other classes, and that organic and cloth have notable missed detections. The battery detector's normalized confusion matrix shows strong separation among its three battery-form classes, while still showing some background false detections. These observations are specific to the recorded validation evaluations and should not be interpreted as field-test results.

The checkpoints are not included in this repository at this stage. See [DATASETS.md](DATASETS.md) for dataset provenance and redistribution notes.

## Application structure

| Path | Purpose |
|---|---|
| `app/app.py` | Streamlit application entry point |
| `app/decision_engine.py` | Waste-routing and safety decision logic |
| `app/live_camera.py` | Camera capture/integration |
| `app/test_decision_engine.py` | Decision-engine tests |

Training scripts and dataset preparation utilities are maintained separately in the project tree. Dataset archives, generated training runs, and submission media should not be committed to Git.

## Requirements and setup

The clean verification environment used Python 3.14.7, Streamlit 1.67.0, Ultralytics 8.4.129, PyTorch 2.15.0+cu132, Torchvision 0.29.2+cu132, OpenCV 5.0.0.93, NumPy 2.5.4, and Pillow 13.0.0.

### Installation order

PyTorch and Torchvision are intentionally not pinned in `requirements.txt`. Their installation depends on the operating system, Python version, and whether the machine uses CPU-only execution or a supported CUDA configuration.

1. Create and activate a Python environment. The commands below use the project's Python 3.14 development environment.
2. Install a compatible PyTorch and Torchvision pair using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Select the options matching your system and run the command it provides.

For a Windows, Python 3.14 environment with a compatible NVIDIA driver, the following CUDA 13.2 pair was successfully tested in the clean verification environment:

```powershell
python -m pip install "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132
```

Use the official selector for other platforms or hardware; do not assume this CUDA-specific command is appropriate for every machine.
3. From the repository root, install the remaining project dependencies:

```powershell
py -3.14 -m pip install -r requirements.txt
```

4. Verify that the core packages import and check whether CUDA is available:

```powershell
py -3.14 -c "import torch, torchvision, cv2, numpy, streamlit, ultralytics; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Model checkpoints and launch

The two trained model checkpoints are not included in this repository. Obtain the authorized checkpoint files separately and place them at these exact relative paths:

- `training_runs/synwastenet_baseline_100ep/weights/best.pt`
- `training_runs/recybat24_experiment6_corrected_100ep/weights/best.pt`

From the repository root, launch the app:

```powershell
py -3.14 -m streamlit run .\app\app.py
```

The clean verification clone passed all 20 decision-engine tests, reported no broken pip requirements, launched the Streamlit interface, loaded both supplied checkpoints, and completed an image-inference smoke test. On the same sample image, its displayed detections matched the original application. This is a smoke test, not a comprehensive performance or regression evaluation.

Run the decision-engine tests with:

```powershell
py -3.14 .\app\test_decision_engine.py
```

The application automatically selects CUDA device 0 when PyTorch reports CUDA as available; otherwise it uses the CPU. The current live-camera implementation uses OpenCV's DirectShow capture backend, so its camera setup is Windows-oriented. Image upload and other application behavior may have different platform requirements.

If you use a different Python or package environment, verify the PyTorch/Torchvision pairing and the remaining package compatibility before running the application.

## Important limitations

- This is a software prototype. Physical sorting is simulated; no motors, actuators, or mechanical sorting mechanism are controlled.
- Model predictions depend on camera angle, lighting, occlusion, object condition, and the training data. A camera cannot reliably detect every hidden hazard or determine every composite material.
- Battery confirmation is limited to the detector's learned battery-form classes and should not be treated as a guarantee that an item is safe.
- Recycling rules differ by location. The current routing table is a prototype policy, not universal disposal guidance.
- The project has not been established as a certified safety system or production-ready product.

## Data and responsible use

The project combines multiple third-party datasets and derived training sets. Their licenses and source-image terms are not interchangeable. Do not assume that public availability permits redistribution. The repository currently documents source and license-review status in [DATASETS.md](DATASETS.md); restricted or unverified images and derived data are intentionally not included.

## Project status

The application, decision engine, and model-training experiments have progressed beyond the original proposal. This repository is still being updated, and documentation, reproducibility, evaluation, and data-permission review remain ongoing.
