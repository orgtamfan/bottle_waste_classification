"""Dataset contract and model helpers for the optional MobileNetV2 classifier."""
from __future__ import annotations

from pathlib import Path

from src.config import CANONICAL_CLASSES, IMAGE_EXTENSIONS, PROJECT_ROOT

DEFAULT_CLASSIFIER_DATA_DIR = PROJECT_ROOT / "assets" / "classifier"
DEFAULT_CLASSIFIER_MODEL_PATH = PROJECT_ROOT / "models" / "classifier_mobilenetv2.keras"
CLASSIFIER_IMAGE_SIZE = (224, 224)


def validate_classifier_dataset(
    data_dir: Path = DEFAULT_CLASSIFIER_DATA_DIR,
    min_images_per_class: int = 5,
) -> dict[str, int]:
    """Verify the classifier dataset directory structure and per-class image counts."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Classifier dataset folder not found: {data_dir}. "
            "Create subdirectories for: " + ", ".join(CANONICAL_CLASSES)
        )

    found_classes = {p.name for p in data_dir.iterdir() if p.is_dir()}
    expected_classes = set(CANONICAL_CLASSES)
    if found_classes != expected_classes:
        raise ValueError(
            f"Classifier dataset must contain exactly {sorted(expected_classes)}; "
            f"found {sorted(found_classes)}."
        )

    counts = {
        name: sum(
            1
            for p in (data_dir / name).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for name in CANONICAL_CLASSES
    }
    insufficient = {k: v for k, v in counts.items() if v < min_images_per_class}
    if insufficient:
        raise ValueError(
            f"At least {min_images_per_class} images per class are required: {insufficient}"
        )
    return counts
