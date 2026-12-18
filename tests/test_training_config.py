"""Tests for training prerequisites, checkpoint promotion, and evaluation guards."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.evaluation.evaluate import verify_test_split_ready
from src.training.train_yolo import (
    TrainingConfig,
    promote_best_checkpoint,
    validate_training_prerequisites,
)


def test_validate_training_prerequisites_fails_on_missing_dataset(tmp_path: Path) -> None:
    class_json = tmp_path / "class_names.json"
    class_json.write_text('["aluminium", "glass", "hdpe", "plastic"]', encoding="utf-8")
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path / "missing_ds"),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "aluminium", 1: "glass", 2: "hdpe", 3: "plastic"},
            }
        ),
        encoding="utf-8",
    )

    cfg = TrainingConfig(data_yaml=data_yaml, class_names_path=class_json)
    with pytest.raises(ValueError, match="Prepared dataset validation failed"):
        validate_training_prerequisites(cfg)


def test_promote_best_checkpoint_backs_up_existing_model(tmp_path: Path) -> None:
    target = tmp_path / "models" / "best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old-weights")

    run_best = tmp_path / "run" / "weights" / "best.pt"
    run_best.parent.mkdir(parents=True)
    run_best.write_bytes(b"new-weights")

    promoted = promote_best_checkpoint(run_best, target, timestamp="20261218T090000Z")
    assert promoted.read_bytes() == b"new-weights"
    backup = tmp_path / "models" / "backups" / "best_20261218T090000Z.pt"
    assert backup.is_file()
    assert backup.read_bytes() == b"old-weights"


def test_promote_best_checkpoint_does_not_overwrite_when_missing(tmp_path: Path) -> None:
    target = tmp_path / "models" / "best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"known-good")

    with pytest.raises(FileNotFoundError):
        promote_best_checkpoint(tmp_path / "missing.pt", target, timestamp="20261218T090000Z")

    assert target.read_bytes() == b"known-good"


def test_verify_test_split_ready_fails_when_empty(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "images" / "test").mkdir(parents=True)
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "aluminium", 1: "glass", 2: "hdpe", 3: "plastic"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Dataset validation failed before evaluation"):
        verify_test_split_ready(data_yaml)
