"""Canonical four-class configuration and validation utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.json"
DEFAULT_DATASET_YAML_PATH = PROJECT_ROOT / "configs" / "bottle_dataset.yaml"
DEFAULT_COMBINED_DATASET_DIR = PROJECT_ROOT / "assets" / "combined_yolo"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
LEGACY_MODEL_PATH = PROJECT_ROOT / "runs" / "bottle_detector" / "weights" / "best.pt"

CANONICAL_CLASSES: tuple[str, ...] = ("aluminium", "glass", "hdpe", "plastic")
CANONICAL_CLASS_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_CLASSES)
}
CANONICAL_ID_TO_CLASS: dict[int, str] = {
    idx: name for idx, name in enumerate(CANONICAL_CLASSES)
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def normalize_names_collection(names: Sequence[str] | Mapping[int | str, str]) -> list[str]:
    """Convert a list/tuple or {id: name} mapping into an ordered list of class names."""
    if isinstance(names, Mapping):
        try:
            int_keys = {int(k): v for k, v in names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Class mapping keys must be integers: {names!r}") from exc
        expected_keys = list(range(len(CANONICAL_CLASSES)))
        if sorted(int_keys.keys()) != expected_keys:
            raise ValueError(
                f"Class IDs must be {expected_keys}; got {sorted(int_keys.keys())}."
            )
        return [int_keys[idx] for idx in expected_keys]

    if isinstance(names, (list, tuple)):
        return list(names)

    raise TypeError(f"Unsupported class names container: {type(names).__name__}")


def validate_class_names(
    names: Sequence[str] | Mapping[int | str, str],
    source: str = "configuration",
) -> tuple[str, ...]:
    """Validate that class names and ordering match CANONICAL_CLASSES exactly."""
    ordered = normalize_names_collection(names)
    if len(ordered) != len(CANONICAL_CLASSES):
        raise ValueError(
            f"Invalid class count in {source}: expected {len(CANONICAL_CLASSES)} "
            f"({list(CANONICAL_CLASSES)}), got {len(ordered)} ({ordered})."
        )
    if tuple(ordered) != CANONICAL_CLASSES:
        raise ValueError(
            f"Class mapping mismatch in {source}: expected {list(CANONICAL_CLASSES)}, "
            f"got {ordered}."
        )
    return CANONICAL_CLASSES


def load_and_validate_class_names_json(
    path: Path = DEFAULT_CLASS_NAMES_PATH,
) -> tuple[str, ...]:
    """Load class_names.json and verify it matches the canonical four-class order."""
    if not path.is_file():
        raise FileNotFoundError(f"Class names file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return validate_class_names(data, source=str(path))


def load_and_validate_dataset_yaml(
    path: Path = DEFAULT_DATASET_YAML_PATH,
) -> dict[str, Any]:
    """Load a YOLO dataset YAML file and validate its canonical class mapping and splits."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset YAML file not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Dataset YAML must be a mapping: {path}")

    if "names" not in config:
        raise ValueError(f"Dataset YAML is missing 'names': {path}")
    validate_class_names(config["names"], source=str(path))

    for required_key in ("train", "val"):
        if not config.get(required_key):
            raise ValueError(f"Dataset YAML is missing '{required_key}' split: {path}")

    train_val = config.get("train")
    val_val = config.get("val")
    test_val = config.get("test")
    if train_val == val_val:
        raise ValueError(f"Dataset YAML 'train' and 'val' must be distinct: {path}")
    if test_val is not None and (test_val == train_val or test_val == val_val):
        raise ValueError(
            f"Dataset YAML 'test' split must be distinct from 'train' and 'val': {path}"
        )

    return config


def resolve_dataset_path(config: Mapping[str, Any], yaml_path: Path) -> Path:
    """Resolve the dataset root directory from a YOLO YAML config."""
    raw_path = config.get("path")
    if not raw_path:
        return yaml_path.parent.resolve()
    candidate = Path(str(raw_path))
    if candidate.is_absolute():
        return candidate
    # Prefer resolving relative to project root if './assets/...' style is used,
    # falling back to yaml_path.parent.
    project_relative = (PROJECT_ROOT / candidate).resolve()
    if project_relative.exists():
        return project_relative
    return (yaml_path.parent / candidate).resolve()
