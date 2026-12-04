"""Train a four-class YOLO bottle-material detector from multiple YOLO datasets."""
import os
import random
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "assets" / "YOLO_imgs"
ALUMINIUM_YOLO_DIR = PROJECT_ROOT / "assets" / "aluminium_yolo"
PET_YOLO_DIR = PROJECT_ROOT / "assets" / "pet_yolo"
PET_CONVERTED_DIR = PROJECT_ROOT / "assets" / "_pet_yolo_bbox"
WORK_DIR = Path(__file__).resolve().parent
TRAIN_LIST_PATH = WORK_DIR / "yolo_train.txt"
VAL_LIST_PATH = WORK_DIR / "yolo_val.txt"
DATA_CONFIG_PATH = WORK_DIR / "bottle_dataset.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
CLASS_NAMES = ["aluminium", "glass", "hdpe", "plastic"]
PLASTIC_CLASS_ID = CLASS_NAMES.index("plastic")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
VALIDATION_SPLIT = 0.2
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 32          # RTX 4060 8 GB VRAM – safe at 640 px with yolo11n/s
WORKERS = 8              # parallel data-loading threads
CACHE = "ram"            # pre-load dataset into RAM for faster epoch iteration; use "disk" if RAM < 8 GB


def valid_label_file(path: Path) -> bool:
    """Return True only for non-empty, valid YOLO label files."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return False

    for line in lines:
        values = line.split()
        if len(values) != 5:
            return False
        try:
            class_id = int(values[0])
            coordinates = [float(value) for value in values[1:]]
        except ValueError:
            return False
        if class_id not in range(len(CLASS_NAMES)):
            return False
        if not all(0.0 <= coordinate <= 1.0 for coordinate in coordinates):
            return False
    return True


def convert_pet_label_to_bbox(src_label: Path, dst_label: Path) -> bool:
    """Convert polygon or bbox YOLO label lines into bbox lines with plastic class ID."""
    lines = src_label.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return False

    bbox_lines = []
    for line in lines:
        values = line.split()
        if len(values) < 5:
            continue
        try:
            coords = [float(v) for v in values[1:]]
        except ValueError:
            continue

        if len(coords) == 4:
            cx, cy, w, h = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
            y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
            w, h = x_max - x_min, y_max - y_min
            cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
        else:
            continue

        if w <= 0.0 or h <= 0.0:
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            continue
        bbox_lines.append(f"{PLASTIC_CLASS_ID} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    if not bbox_lines:
        return False
    dst_label.parent.mkdir(parents=True, exist_ok=True)
    dst_label.write_text("\n".join(bbox_lines) + "\n", encoding="utf-8")
    return True


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect_roboflow_split(base_dir: Path, split_name: str, convert_pet: bool = False) -> tuple[list[str], int]:
    """Collect valid image paths from a Roboflow-style split (images/ + labels/)."""
    img_dir = base_dir / split_name / "images"
    lbl_dir = base_dir / split_name / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return [], 0

    collected = []
    skipped = 0
    for image_path in sorted(img_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = lbl_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            skipped += 1
            continue

        if convert_pet:
            dst_img = PET_CONVERTED_DIR / split_name / "images" / image_path.name
            dst_lbl = PET_CONVERTED_DIR / split_name / "labels" / f"{image_path.stem}.txt"
            if not convert_pet_label_to_bbox(label_path, dst_lbl):
                skipped += 1
                continue
            link_or_copy(image_path, dst_img)
            collected.append(dst_img.resolve().as_posix())
        else:
            if not valid_label_file(label_path):
                skipped += 1
                continue
            collected.append(image_path.resolve().as_posix())

    return collected, skipped


def prepare_dataset_lists() -> tuple[int, int, int]:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"YOLO dataset folder not found: {DATA_DIR}")

    valid_images = []
    skipped = 0
    for image_path in sorted(DATA_DIR.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = image_path.with_suffix(".txt")
        if not label_path.is_file() or not valid_label_file(label_path):
            skipped += 1
            continue
        valid_images.append(image_path.resolve().as_posix())

    random.Random(SEED).shuffle(valid_images)
    validation_count = max(1, round(len(valid_images) * VALIDATION_SPLIT))
    val_images = valid_images[:validation_count]
    train_images = valid_images[validation_count:]

    # Add aluminium_yolo dataset (train/test -> train, valid -> val)
    if ALUMINIUM_YOLO_DIR.is_dir():
        alu_train, s1 = collect_roboflow_split(ALUMINIUM_YOLO_DIR, "train")
        alu_test, s2 = collect_roboflow_split(ALUMINIUM_YOLO_DIR, "test")
        alu_val, s3 = collect_roboflow_split(ALUMINIUM_YOLO_DIR, "valid")
        train_images.extend(alu_train + alu_test)
        val_images.extend(alu_val)
        skipped += s1 + s2 + s3
        print(f"Added aluminium_yolo: {len(alu_train) + len(alu_test)} train, {len(alu_val)} val")

    # Add pet_yolo dataset (convert polygon -> bbox, remap class 0 -> 3 plastic)
    if PET_YOLO_DIR.is_dir():
        pet_train, s1 = collect_roboflow_split(PET_YOLO_DIR, "train", convert_pet=True)
        pet_val, s2 = collect_roboflow_split(PET_YOLO_DIR, "valid", convert_pet=True)
        train_images.extend(pet_train)
        val_images.extend(pet_val)
        skipped += s1 + s2
        print(f"Added pet_yolo (converted to bbox): {len(pet_train)} train, {len(pet_val)} val")

    if len(train_images) < len(CLASS_NAMES) * 5:
        raise ValueError("Not enough valid labeled images for training.")

    random.Random(SEED).shuffle(train_images)
    random.Random(SEED).shuffle(val_images)

    TRAIN_LIST_PATH.write_text("\n".join(train_images) + "\n", encoding="utf-8")
    VAL_LIST_PATH.write_text("\n".join(val_images) + "\n", encoding="utf-8")
    dataset_config = {
        "train": TRAIN_LIST_PATH.resolve().as_posix(),
        "val": VAL_LIST_PATH.resolve().as_posix(),
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    DATA_CONFIG_PATH.write_text(
        yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8"
    )
    return len(train_images), len(val_images), skipped


def main():
    train_count, val_count, skipped = prepare_dataset_lists()
    print(
        f"Prepared {train_count} training and {val_count} validation images "
        f"({skipped} invalid or unlabeled images skipped)."
    )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Ultralytics training device: {device}")

    # Use yolo11s (small) instead of nano – better accuracy, still fits 8 GB VRAM at batch=32
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(DATA_CONFIG_PATH),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=device,
        workers=WORKERS,
        cache=CACHE,            # pre-load dataset into RAM/disk for faster iterations
        amp=True,               # mixed-precision (FP16) – halves VRAM usage, 2× faster
        optimizer="AdamW",      # converges faster than SGD for small datasets
        lr0=0.001,              # initial learning rate
        cos_lr=True,            # cosine LR decay for smoother convergence
        patience=20,            # stop early if no improvement for 20 epochs
        project=str(RUNS_DIR),
        name="bottle_detector",
        exist_ok=True,
        verbose=True,
    )
    print(f"Best detector: {RUNS_DIR / 'bottle_detector' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
