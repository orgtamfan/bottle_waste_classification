# Bottle Waste Classification

A Windows desktop computer-vision application that detects and classifies bottle and container waste in real time using **Ultralytics YOLO** and **OpenCV**.

> **Disclaimer:** Predictions are visual model estimates based on training labels, not laboratory or chemical material verification.

## Supported Classes

The detector uses four canonical classes in this exact order (`class_names.json` and `configs/bottle_dataset.yaml`):

| ID | Class | Scope |
| --- | --- | --- |
| `0` | `aluminium` | Aluminium containers and cans |
| `1` | `glass` | Glass bottles and containers |
| `2` | `hdpe` | HDPE containers |
| `3` | `plastic` | Other plastic containers in scope, including PET |

## Repository Structure

```text
bottle_waste_classification/
├── configs/
│   └── bottle_dataset.yaml       # Canonical YOLO dataset config
├── docs/
│   ├── dataset.md                # Dataset sources, splits, and validation
│   └── evaluation.md             # Independent test evaluation guide
├── src/
│   ├── config.py                 # Canonical class mapping & validation
│   ├── dataset/prepare.py        # Deterministic dataset prep & leak checks
│   ├── detection/
│   │   ├── detector.py           # YOLO detector wrapper & drawing
│   │   └── live_camera.py        # Windows webcam application
│   ├── training/
│   │   ├── train_yolo.py         # Reproducible YOLO training
│   │   └── train_classifier.py   # Optional MobileNetV2 experiment
│   ├── classification/
│   │   └── classifier.py         # Optional MobileNetV2 dataset contract
│   └── evaluation/evaluate.py    # Independent test-set evaluation
├── tests/                        # Automated pytest suite
├── class_names.json              # Canonical class list
├── live_camera.py                # Root webcam launcher
├── requirements.txt              # Standard CPU/YOLO dependencies
└── requirements-gpu.txt          # Legacy DirectML Python 3.10 environment
```

## Installation (Windows)

From PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For development and running tests, install `requirements-dev.txt`:

```powershell
python -m pip install -r requirements-dev.txt
```

For the optional MobileNetV2 image-classification experiment (requires TensorFlow), install `requirements-classifier.txt`:

```powershell
python -m pip install -r requirements-classifier.txt
```

### GPU Notes

- **NVIDIA CUDA GPU (recommended):** Install a CUDA-enabled PyTorch build matching your driver after activating `.venv`, then install `requirements.txt`.
- **Legacy Windows DirectML (optional MobileNetV2 experiment only):** Use Python 3.10 in a separate `.venv-gpu` environment:

```powershell
py -3.10 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
```

## Dataset Preparation

Place local source datasets under `assets/` (`YOLO_imgs/`, `aluminium_yolo/`, `pet_yolo/`). Datasets are gitignored.

Prepare the combined, leak-free YOLO dataset and verify split disjointness:

```powershell
python -m src.dataset.prepare --seed 42
```

To validate an existing prepared dataset without modifying files:

```powershell
python -m src.dataset.prepare --validate-only
```

See [docs/dataset.md](docs/dataset.md) for source mapping rules and manifest details.

## Training (YOLO Detector)

```powershell
python -m src.training.train_yolo --epochs 50 --batch 32
```

Training validates `class_names.json`, `configs/bottle_dataset.yaml`, and dataset split integrity before starting. Each run saves metadata (`run_metadata.json`) and checkpoints under `outputs/runs/<run_name>_<timestamp>/`, then promotes `best.pt` to `models/best.pt` (backing up any prior `models/best.pt`).

## Evaluation

Evaluate the trained checkpoint on the independent `test` split:

```powershell
python -m src.evaluation.evaluate --weights models/best.pt --data configs/bottle_dataset.yaml
```

Reports are saved to `outputs/evaluation/eval_<timestamp>/` (`metrics.json` and `metrics.md`). See [docs/evaluation.md](docs/evaluation.md).

## Live Webcam Detection

Ensure `models/best.pt` exists (or pass `--weights path\to\best.pt`), then run:

```powershell
python live_camera.py
```

Optional flags:

```powershell
python -m src.detection.live_camera --weights models/best.pt --conf 0.40 --frame-skip 3 --camera-index 0
```

### Keyboard Controls

- **Q** — Quit and release camera resources.
- **C** — Switch to the next available camera.

## Optional MobileNetV2 Classifier (Separate Experiment)

`src/training/train_classifier.py` (and backward-compatible `machine_model/machine_model/train.py`) is a standalone whole-image MobileNetV2 classifier. It is **not** used by `live_camera.py` and expects its own directory tree under `assets/classifier/{aluminium,glass,hdpe,plastic}/` so it does not conflict with YOLO datasets.

```powershell
python -m src.training.train_classifier
```

## Running Automated Tests

```powershell
python -m pytest -v
```

## Troubleshooting

- **`YOLO detector model is missing`:** Train the detector first (`python -m src.training.train_yolo`) or pass `--weights <path>`.
- **`No working camera found`:** Verify your webcam is connected, enabled in Windows Privacy settings, and not locked by another application.
- **`Class mapping mismatch`:** Ensure `class_names.json`, `configs/bottle_dataset.yaml`, and the loaded `.pt` weights all use `["aluminium", "glass", "hdpe", "plastic"]`.

## License & Attribution

Licensed under the MIT License; see [LICENSE](LICENSE). Local datasets (`YOLO_imgs`, `aluminium_yolo`, `pet_yolo`) retain their respective upstream licenses and attributions.
