"""Tests for canonical four-class mapping and configuration consistency."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.config import (
    CANONICAL_CLASSES,
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_DATASET_YAML_PATH,
    load_and_validate_class_names_json,
    load_and_validate_dataset_yaml,
    validate_class_names,
)


def test_canonical_classes_exact_order() -> None:
    assert CANONICAL_CLASSES == ("aluminium", "glass", "hdpe", "plastic")
    assert len(CANONICAL_CLASSES) == 4


def test_repo_class_names_json_matches_canonical() -> None:
    loaded = load_and_validate_class_names_json(DEFAULT_CLASS_NAMES_PATH)
    assert loaded == CANONICAL_CLASSES


def test_repo_dataset_yaml_matches_canonical() -> None:
    config = load_and_validate_dataset_yaml(DEFAULT_DATASET_YAML_PATH)
    assert config["names"] == {
        0: "aluminium",
        1: "glass",
        2: "hdpe",
        3: "plastic",
    }
    assert config["train"] != config["val"]
    assert config["test"] not in (config["train"], config["val"])


def test_swapped_class_order_is_rejected() -> None:
    swapped = ["aluminium", "glass", "plastic", "hdpe"]
    with pytest.raises(ValueError, match="Class mapping mismatch"):
        validate_class_names(swapped, source="test")


def test_wrong_class_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid class count"):
        validate_class_names(["aluminium", "glass", "hdpe"], source="test")


def test_yaml_with_swapped_order_fails_validation(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "aluminium", 1: "glass", 2: "plastic", 3: "hdpe"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Class mapping mismatch"):
        load_and_validate_dataset_yaml(bad_yaml)


def test_json_with_wrong_order_fails_validation(tmp_path: Path) -> None:
    bad_json = tmp_path / "class_names.json"
    bad_json.write_text(
        json.dumps(["aluminium", "glass", "plastic", "hdpe"]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Class mapping mismatch"):
        load_and_validate_class_names_json(bad_json)
