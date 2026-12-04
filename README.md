# Bottle Material Classification

A Windows webcam application for detecting and classifying bottles and
containers by material. The live application uses an Ultralytics YOLO
object-detection model and displays a bounding box, class, and confidence for
each detection.

The detector uses these four classes, in this exact order:

| ID | Class | Scope |
| --- | --- | --- |
| 0 | `aluminium` | Aluminium containers and cans |
| 1 | `glass` | Glass containers |
| 2 | `hdpe` | HDPE containers |
| 3 | `plastic` | Other plastic containers, including PET |

## Project layout

```text
assets/                                  # Local data; not tracked by Git
  aluminium/                             # Image-classifier data
  glass/
  hdpe/
  plastic/
  YOLO_imgs/                             # Flat YOLO image/.txt pairs
  aluminium_yolo/
    train/{images,labels}/
    valid/{images,labels}/
    test/{images,labels}/
  pet_yolo/
    train/{images,labels}/
    valid/{images,labels}/
machine_model/machine_model/
  train.py                               # MobileNetV2 image classifier
  train_yolo.py                          # Four-class YOLO detector
live_camera.py                           # Webcam detector
```

`assets/` is excluded from Git. Keep image and label files locally in the
layouts above; for YOLO datasets, image and label filenames must have matching
stems (for example, `images/item.jpg` and `labels/item.txt`).

### Detector data preparation

Run the detector training script from the repository root:

```powershell
python machine_model/machine_model/train_yolo.py
```

The script combines the available data as follows:

- `assets/YOLO_imgs/`: reads flat image and YOLO `.txt` pairs, then makes a
  deterministic 80/20 train/validation split.
- `assets/aluminium_yolo/`: reads the `train`, `test`, and `valid` splits;
  its `train` and `test` images are used for training, and `valid` images
  for validation.
- `assets/pet_yolo/`: reads `train` and `valid`. Polygon annotations are
  converted to bounding boxes and assigned to class ID 3 (`plastic`). The
  converted data is generated under `assets/_pet_yolo_bbox/`.

YOLO annotations must use normalized coordinates in the standard YOLO format.
The detector expects four class IDs (`0`–`3`) for `YOLO_imgs` and
`aluminium_yolo`. PET annotations are remapped to `plastic` by the training
script. The generated training/validation image lists and dataset YAML are
stored in `machine_model/machine_model/`.

The best detector is saved to
`runs/bottle_detector/weights/best.pt`. Training also uses `yolo11s.pt` as its
starting model; Ultralytics may download that weight if it is not present
locally. Training output, generated dataset files, and model weights are local
artifacts and are not tracked by Git.

## Installation (Windows)

From PowerShell in the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the legacy native-Windows DirectML setup, use Python 3.10 and the separate
GPU environment instead:

```powershell
py -3.10 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
```

`requirements-gpu.txt` pins an older TensorFlow/DirectML stack; use it only
when that compatibility setup is needed. The standard requirements are used
for YOLO training and the webcam detector.

## Run the webcam detector

Train the detector first, then run:

```powershell
python live_camera.py
```

The application scans camera indexes 0–5 and opens the first working webcam.
It runs detection every few frames, uses a confidence threshold of 0.40, and
shows the current detection count.

- **Q** — quit.
- **C** — switch to another working camera.

If `runs/bottle_detector/weights/best.pt` is missing, train the detector first.
The older launcher remains available:

```powershell
python machine_model/machine_model/test_model.py
```

## Separate image-classification model

`machine_model/machine_model/train.py` is a separate MobileNetV2 image
classifier. It classifies an entire image as one of the four materials; it
does not produce bounding boxes and is not used by `live_camera.py`. Its
expected image folders are:

```text
assets/
  aluminium/
  glass/
  hdpe/
  plastic/
```

Train it with:

```powershell
python machine_model/machine_model/train.py
```

It saves `model_terbaik.keras` and updates `class_names.json`. The classifier
script currently requires these to be the only directories directly under
`assets/`; the YOLO dataset folders shown above cause its directory check to
fail. Keep the classifier dataset in a separate workspace or adapt that
script before using this legacy training path alongside the YOLO datasets.

## Evaluation notes

- The webcam detector can locate multiple objects in a frame; detections
  depend on the quality and coverage of the training annotations.
- The aluminium dataset's `test` split is currently included in detector
  training by `train_yolo.py`. Do not treat it as a held-out evaluation set.
- The PET dataset currently has `train` and `valid` splits only.
- Evaluate on independent, held-out images and report appropriate metrics
  such as precision, recall, and mAP. Avoid near-duplicate images across
  training and evaluation splits.
- Define the research scope consistently: decide whether aluminium includes
  cans, and whether PET belongs in the broader `plastic` class.
