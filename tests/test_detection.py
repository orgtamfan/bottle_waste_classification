"""Tests for YOLO detector wrapper and webcam camera handling."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.detection.detector import BottleDetector, resolve_model_path
from src.detection.live_camera import open_first_available_camera, switch_camera


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = value

    def item(self) -> float:
        return self._value


class _FakeCoords:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


class _FakeBox:
    def __init__(self, xyxy: list[float], cls_id: int, conf: float) -> None:
        self.xyxy = [_FakeCoords(xyxy)]
        self.cls = [_FakeScalar(cls_id)]
        self.conf = [_FakeScalar(conf)]


class _FakeResult:
    def __init__(self, boxes: list[_FakeBox]) -> None:
        self.boxes = boxes


class _FakeYOLO:
    def __init__(self, names: dict[int, str]) -> None:
        self.names = names

    def __call__(self, frame, imgsz=640, conf=0.4, verbose=False):  # noqa: ANN001, ANN202
        return [
            _FakeResult(
                [
                    _FakeBox([10, 20, 100, 200], 2, 0.91),
                    _FakeBox([110, 30, 200, 220], 3, 0.85),
                ]
            )
        ]


class _FakeCapture:
    def __init__(self, opened: bool, frame_ok: bool) -> None:
        self._opened = opened
        self._frame_ok = frame_ok
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):  # noqa: ANN202
        return (self._frame_ok, object() if self._frame_ok else None)

    def release(self) -> None:
        self.released = True


def test_resolve_model_path_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="YOLO model file not found"):
        resolve_model_path(tmp_path / "missing.pt")


def test_detector_rejects_mismatched_model_classes(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"stub")

    def bad_loader(_: str) -> _FakeYOLO:
        return _FakeYOLO({0: "aluminium", 1: "glass", 2: "plastic", 3: "hdpe"})

    with pytest.raises(ValueError, match="Class mapping mismatch"):
        BottleDetector(model_path=weights, model_loader=bad_loader)


def test_detector_returns_canonical_class_names(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"stub")

    def good_loader(_: str) -> _FakeYOLO:
        return _FakeYOLO({0: "aluminium", 1: "glass", 2: "hdpe", 3: "plastic"})

    detector = BottleDetector(model_path=weights, model_loader=good_loader)
    detections = detector.detect(frame=object())
    assert len(detections) == 2
    assert detections[0].class_name == "hdpe"
    assert detections[1].class_name == "plastic"


def test_open_first_available_camera_releases_failed_and_raises() -> None:
    captures = [_FakeCapture(False, False), _FakeCapture(True, False)]

    with pytest.raises(RuntimeError, match="No working camera found"):
        open_first_available_camera(scan_limit=2, capture_factory=lambda idx: captures[idx])

    assert all(cap.released for cap in captures)


def test_switch_camera_selects_next_working_index() -> None:
    captures = {
        0: _FakeCapture(True, True),
        1: _FakeCapture(False, False),
        2: _FakeCapture(True, True),
    }

    cam, new_idx = switch_camera(current_index=0, scan_limit=3, capture_factory=lambda idx: captures[idx])
    assert cam is captures[2]
    assert new_idx == 2
    assert captures[1].released is True
