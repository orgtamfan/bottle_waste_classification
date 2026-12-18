"""Reproducible YOLO training pipeline for the four-class bottle detector."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_DATASET_YAML_PATH,
    DEFAULT_MODEL_PATH,
    PROJECT_ROOT,
    load_and_validate_class_names_json,
    load_and_validate_dataset_yaml,
    resolve_dataset_path,
)
from src.dataset.prepare import ValidationReport, validate_prepared_dataset


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for a reproducible YOLO training run."""

    data_yaml: Path = DEFAULT_DATASET_YAML_PATH
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH
    base_model: str = "yolo11s.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 32
    workers: int = 8
    cache: str = "ram"
    optimizer: str = "AdamW"
    lr0: float = 0.001
    cos_lr: bool = True
    patience: int = 20
    amp: bool = True
    seed: int = 42
    output_dir: Path = PROJECT_ROOT / "outputs" / "runs"
    run_name: str = "bottle_detector"
    promoted_model_path: Path = DEFAULT_MODEL_PATH


def validate_training_prerequisites(config: TrainingConfig) -> tuple[dict[str, Any], ValidationReport]:
    """Validate class mapping, dataset YAML, and prepared dataset before training."""
    load_and_validate_class_names_json(config.class_names_path)
    dataset_config = load_and_validate_dataset_yaml(config.data_yaml)
    dataset_dir = resolve_dataset_path(dataset_config, config.data_yaml)

    report = validate_prepared_dataset(dataset_dir)
    if not report.is_valid:
        summary = json.dumps(report.to_dict(), indent=2)
        raise ValueError(f"Prepared dataset validation failed:\n{summary}")

    return dataset_config, report


def promote_best_checkpoint(
    run_best_path: Path,
    target_path: Path,
    timestamp: str,
) -> Path:
    """Copy a newly trained best.pt to target_path after backing up any existing model."""
    if not run_best_path.is_file():
        raise FileNotFoundError(f"Expected trained checkpoint not found: {run_best_path}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file():
        backup_dir = target_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"{target_path.stem}_{timestamp}{target_path.suffix}"
        shutil.copy2(target_path, backup_path)

    shutil.copy2(run_best_path, target_path)
    return target_path


def build_run_metadata(
    config: TrainingConfig,
    device: Any,
    dataset_report: ValidationReport,
    timestamp: str,
) -> dict[str, Any]:
    """Collect configuration and software environment metadata for reproducibility."""
    import torch
    import ultralytics

    serialized_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }
    return {
        "timestamp_utc": timestamp,
        "config": serialized_config,
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "ultralytics": ultralytics.__version__,
        },
        "dataset_summary": {
            "split_image_counts": dataset_report.split_image_counts,
            "split_class_counts": dataset_report.split_class_counts,
        },
    }


def run_training(config: TrainingConfig) -> Path:
    """Validate prerequisites, train YOLO, record metadata, and return best.pt path."""
    _, report = validate_training_prerequisites(config)

    import torch
    from ultralytics import YOLO

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{config.run_name}_{timestamp}"
    run_dir = config.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    device: Any = 0 if torch.cuda.is_available() else "cpu"
    metadata = build_run_metadata(config, device, report, timestamp)
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Starting YOLO training run: {run_id}")
    print(f"Ultralytics training device: {device}")

    model = YOLO(config.base_model)
    model.train(
        data=str(config.data_yaml),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=device,
        workers=config.workers,
        cache=config.cache,
        amp=config.amp,
        optimizer=config.optimizer,
        lr0=config.lr0,
        cos_lr=config.cos_lr,
        patience=config.patience,
        seed=config.seed,
        project=str(config.output_dir),
        name=run_id,
        exist_ok=True,
        verbose=True,
    )

    run_best = run_dir / "weights" / "best.pt"
    promoted = promote_best_checkpoint(run_best, config.promoted_model_path, timestamp)
    print(f"Run best checkpoint: {run_best}")
    print(f"Promoted checkpoint: {promoted}")
    return promoted


def parse_args(argv: list[str] | None = None) -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train the four-class YOLO bottle detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_YAML_PATH)
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=str, default="ram")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="bottle_detector")
    args = parser.parse_args(argv)
    return TrainingConfig(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        seed=args.seed,
        run_name=args.run_name,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
