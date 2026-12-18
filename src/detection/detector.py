"""YOLO bottle-waste detector wrapper and visualization helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import (
    CANONICAL_CLASSES,
    DEFAULT_MODEL_PATH,
    LEGACY_MODEL_PATH,
    validate_class_names,
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.40
DEFAULT_IMAGE_SIZE = 640
BOX_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 180, 255),
    (255, 180, 0),
    (180, 0, 255),
    (0, 220, 80),
)


@dataclass(frozen=True)
class Detection:
    """Single object detection result."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    class_name: str
    confidence: float


def resolve_model_path(model_path: Path | None = None) -> Path:
    """Locate a trained YOLO checkpoint or raise a clear FileNotFoundError."""
    if model_path is not None:
        if model_path.is_file():
            return model_path
        raise FileNotFoundError(
            f"YOLO model file not found at '{model_path}'. "
            "Train a model with 'python -m src.training.train_yolo' or pass --weights."
        )

    for candidate in (DEFAULT_MODEL_PATH, LEGACY_MODEL_PATH):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "YOLO detector model is missing. Expected weights at "
        f"'{DEFAULT_MODEL_PATH}' (or legacy '{LEGACY_MODEL_PATH}'). "
        "Run 'python -m src.training.train_yolo' first or pass --weights."
    )


class BottleDetector:
    """Ultralytics YOLO detector locked to the canonical four-class mapping."""

    def __init__(
        self,
        model_path: Path | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        image_size: int = DEFAULT_IMAGE_SIZE,
        model_loader: Any | None = None,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in (0, 1], got {confidence_threshold}"
            )
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")

        self.model_path = resolve_model_path(model_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size

        if model_loader is None:
            from ultralytics import YOLO

            model_loader = YOLO

        try:
            self.model = model_loader(str(self.model_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model from '{self.model_path}': {exc}"
            ) from exc

        validate_class_names(self.model.names, source=f"model '{self.model_path}'")

    def detect(self, frame: Any) -> list[Detection]:
        """Run object detection on a single BGR frame."""
        result = self.model(
            frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            class_id = int(box.cls[0].item())
            if class_id not in range(len(CANONICAL_CLASSES)):
                raise ValueError(
                    f"Model predicted out-of-range class ID {class_id}; "
                    f"expected 0..{len(CANONICAL_CLASSES) - 1}."
                )
            confidence = float(box.conf[0].item())
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    class_id=class_id,
                    class_name=CANONICAL_CLASSES[class_id],
                    confidence=confidence,
                )
            )
        return detections


def draw_detections(frame: Any, detections: Sequence[Detection]) -> None:
    """Draw bounding boxes, canonical class names, and confidence scores onto frame."""
    import cv2

    for det in detections:
        color = BOX_COLORS[det.class_id % len(BOX_COLORS)]
        label = f"{det.class_name}: {det.confidence:.1%}"
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_top = max(0, det.y1 - label_height - baseline - 8)
        cv2.rectangle(
            frame,
            (det.x1, label_top),
            (det.x1 + label_width + 8, det.y1),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (det.x1 + 4, det.y1 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
