"""Backward-compatible launcher for the live webcam detector."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.live_camera import main

if __name__ == "__main__":
    raise SystemExit(main())
