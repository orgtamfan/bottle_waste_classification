# Model Evaluation Guide

## Evaluation Protocol

Model accuracy must be measured on the independent `test` split defined in `configs/bottle_dataset.yaml`, never on training metrics or ad-hoc webcam examples alone.

Before running evaluation, `src/evaluation/evaluate.py` verifies:
1. `class_names.json` and `configs/bottle_dataset.yaml` match the canonical four-class order.
2. The `test` split directory exists and contains images.
3. The loaded checkpoint's `model.names` matches the canonical four-class order.

## Running Evaluation

```powershell
python -m src.evaluation.evaluate --weights models/best.pt --data configs/bottle_dataset.yaml
```

## Outputs

Each run writes a timestamped folder under `outputs/evaluation/eval_<timestamp>/`:
- `metrics.json`: Checkpoint path, dataset config, evaluation settings, overall metrics (`precision`, `recall`, `map50`, `map50_95`), per-class metrics, and confusion matrix.
- `metrics.md`: Human-readable Markdown summary table.
- `plots/`: Ultralytics validation plots and confusion matrix images.
