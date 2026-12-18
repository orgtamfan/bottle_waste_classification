"""Backward-compatible wrapper for optional MobileNetV2 classifier training."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_classifier import main

if __name__ == "__main__":
    raise SystemExit(main())
