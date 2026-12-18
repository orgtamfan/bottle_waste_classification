# Dataset Preparation and Validation

## Canonical Four-Class Mapping

All YOLO annotations, configs, training runs, evaluations, and webcam labels use this exact class order:

| Class ID | Name | Scope |
| --- | --- | --- |
| `0` | `aluminium` | Aluminium containers and cans |
| `1` | `glass` | Glass bottles and containers |
| `2` | `hdpe` | Containers identified as HDPE |
| `3` | `plastic` | Other plastic containers in scope, including PET |

Rules:
- PET annotations are mapped to `plastic` (`3`), never `hdpe` (`2`).
- Class IDs are never inferred from alphabetical folder order.

## Supported Source Datasets

Place local datasets under `assets/` (gitignored):

- `assets/YOLO_imgs/`: Flat image and `.txt` YOLO label pairs. Deterministically split into `70%` train, `15%` val, `15%` test.
- `assets/aluminium_yolo/`: Roboflow-style `train/`, `valid/`, and `test/` splits. Its `test` split is preserved strictly in `test` and is never included in `train`.
- `assets/pet_yolo/`: Roboflow-style `train/` and `valid/` splits. Polygon or bounding-box labels are converted to normalized YOLO bounding boxes and mapped to class `3` (`plastic`). When no `test/` folder is present, `15%` of `train` is held out deterministically into `test`.

## Running Preparation and Validation

Prepare the combined dataset under `assets/combined_yolo/` and generate `assets/combined_yolo/manifest.json`:

```powershell
python -m src.dataset.prepare --seed 42
```

Validate an existing prepared dataset without modifying files:

```powershell
python -m src.dataset.prepare --validate-only
```

Checks performed:
- Non-empty, well-formed 5-token YOLO bounding-box lines (`class_id cx cy w h`)
- Normalized coordinates in `[0, 1]` and positive width/height in `(0, 1]`
- Canonical class IDs in `0..3`
- SHA-256 content deduplication across splits (`test -> val -> train` priority) so no image appears in more than one split

## Limitations

- Visual labels reflect dataset annotations, not laboratory or chemical material verification.
- Visually similar containers (for example, translucent HDPE vs. PET) may be confused under poor lighting or occlusion.
