"""Windows live webcam application for four-class bottle waste detection."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

from src.detection.detector import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    BottleDetector,
    Detection,
    draw_detections,
)

DEFAULT_CAMERA_SCAN_LIMIT = 6
DEFAULT_PREDICT_EVERY_N_FRAMES = 3
MAX_CONSECUTIVE_READ_FAILURES = 10


def _default_capture_factory(index: int) -> Any:
    import cv2

    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def open_camera_at_index(
    index: int,
    capture_factory: Callable[[int], Any] | None = None,
) -> Any | None:
    """Open a specific camera index and verify it can read at least one frame."""
    factory = capture_factory or _default_capture_factory
    camera = factory(index)
    if not camera.isOpened():
        camera.release()
        return None
    ok, frame = camera.read()
    if ok and frame is not None:
        return camera
    camera.release()
    return None


def open_first_available_camera(
    scan_limit: int = DEFAULT_CAMERA_SCAN_LIMIT,
    preferred_index: int | None = None,
    capture_factory: Callable[[int], Any] | None = None,
) -> tuple[Any, int]:
    """Open the preferred camera or scan indexes 0..scan_limit-1 for a working webcam."""
    if preferred_index is not None:
        camera = open_camera_at_index(preferred_index, capture_factory=capture_factory)
        if camera is not None:
            print(f"Webcam detected at camera index {preferred_index}.")
            return camera, preferred_index
        raise RuntimeError(
            f"Requested camera index {preferred_index} is unavailable. "
            "Check your webcam connection or omit --camera-index to auto-scan."
        )

    for index in range(scan_limit):
        camera = open_camera_at_index(index, capture_factory=capture_factory)
        if camera is not None:
            print(f"Webcam detected at camera index {index}.")
            return camera, index

    raise RuntimeError(
        "No working camera found. Connect/enable your webcam and close other apps using it."
    )


def switch_camera(
    current_index: int,
    scan_limit: int = DEFAULT_CAMERA_SCAN_LIMIT,
    capture_factory: Callable[[int], Any] | None = None,
) -> tuple[Any | None, int]:
    """Try opening the next available camera index after current_index."""
    for offset in range(1, scan_limit):
        index = (current_index + offset) % scan_limit
        camera = open_camera_at_index(index, capture_factory=capture_factory)
        if camera is not None:
            return camera, index
    return None, current_index


def run_webcam_loop(
    detector: BottleDetector,
    scan_limit: int = DEFAULT_CAMERA_SCAN_LIMIT,
    preferred_index: int | None = None,
    predict_every_n_frames: int = DEFAULT_PREDICT_EVERY_N_FRAMES,
) -> None:
    """Run the OpenCV live detection window until the user quits or camera fails."""
    import cv2

    if predict_every_n_frames < 1:
        raise ValueError(
            f"predict_every_n_frames must be >= 1, got {predict_every_n_frames}"
        )

    camera, camera_index = open_first_available_camera(
        scan_limit=scan_limit,
        preferred_index=preferred_index,
    )
    detections: list[Detection] = []
    frame_count = 0
    read_failures = 0
    window_name = "Bottle Material Detector - Q: quit | C: change camera"

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    print("Camera stream interrupted (repeated frame read failures).")
                    break
                continue
            read_failures = 0

            frame_count += 1
            if frame_count == 1 or frame_count % predict_every_n_frames == 0:
                try:
                    detections = detector.detect(frame)
                except Exception as error:
                    detections = []
                    print(f"Prediction error: {error}")

            draw_detections(frame, detections)
            cv2.rectangle(frame, (10, 10), (frame.shape[1] - 10, 48), (25, 25, 25), -1)
            cv2.putText(
                frame,
                f"Detected bottles: {len(detections)}",
                (24, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Camera {camera_index} | Q: quit | C: switch camera",
                (16, frame.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                new_camera, new_index = switch_camera(camera_index, scan_limit=scan_limit)
                if new_camera is not None:
                    camera.release()
                    camera, camera_index = new_camera, new_index
                    detections, frame_count, read_failures = [], 0, 0
                    print(f"Switched to camera index {camera_index}.")
                else:
                    print("No other working camera was found.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera closed.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live webcam detection for aluminium, glass, HDPE, and plastic bottles."
    )
    parser.add_argument("--weights", type=Path, default=None, help="Path to YOLO .pt weights.")
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Confidence threshold in (0, 1].",
    )
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Inference size.")
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=DEFAULT_PREDICT_EVERY_N_FRAMES,
        help="Run YOLO inference every N frames.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Specific camera index to open instead of auto-scanning.",
    )
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=DEFAULT_CAMERA_SCAN_LIMIT,
        help="Maximum camera indexes to probe during auto-scan.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("Loading trained YOLO detector...")
    detector = BottleDetector(
        model_path=args.weights,
        confidence_threshold=args.conf,
        image_size=args.imgsz,
    )
    run_webcam_loop(
        detector=detector,
        scan_limit=args.scan_limit,
        preferred_index=args.camera_index,
        predict_every_n_frames=args.frame_skip,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
