"""Deterministic dataset preparation, normalization, and validation for YOLO."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.config import (
    CANONICAL_CLASSES,
    CANONICAL_CLASS_TO_ID,
    DEFAULT_COMBINED_DATASET_DIR,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
)

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
DEFAULT_SEED = 42
PLASTIC_CLASS_ID = CANONICAL_CLASS_TO_ID["plastic"]
IMBALANCE_RATIO_WARNING_THRESHOLD = 5.0


@dataclass(frozen=True)
class LabelIssue:
    """Represents a single invalid, missing, or orphan label/image issue."""

    path: str
    reason: str


@dataclass
class ValidationReport:
    """Summary of dataset validation across train, val, and test splits."""

    dataset_dir: str
    is_valid: bool
    split_image_counts: dict[str, int] = field(default_factory=dict)
    split_negative_counts: dict[str, int] = field(default_factory=dict)
    split_class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    class_distribution_pct: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    issues: list[LabelIssue] = field(default_factory=list)
    cross_split_duplicates: list[dict[str, str]] = field(default_factory=list)
    near_duplicates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_dir": self.dataset_dir,
            "is_valid": self.is_valid,
            "split_image_counts": self.split_image_counts,
            "split_negative_counts": self.split_negative_counts,
            "split_class_counts": self.split_class_counts,
            "class_distribution_pct": self.class_distribution_pct,
            "warnings": self.warnings,
            "issues": [asdict(issue) for issue in self.issues],
            "cross_split_duplicates": self.cross_split_duplicates,
            "near_duplicates": self.near_duplicates,
        }


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_image_readable(path: Path) -> tuple[bool, str | None]:
    """Verify that an image file is non-empty and readable by Pillow."""
    if not path.is_file():
        return False, "missing_image_file"
    if path.stat().st_size == 0:
        return False, "empty_image_file"
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.verify()
        return True, None
    except Exception as exc:
        return False, f"unreadable_image:{type(exc).__name__}"


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    from PIL import Image

    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            if pixels[row_start + col] > pixels[row_start + col + 1]:
                bits |= 1 << (row * hash_size + col)
    return bits


def find_near_duplicates(
    dataset_dir: Path,
    threshold: int = 6,
) -> list[dict[str, Any]]:
    """Audit dataset splits for visually similar images using dHash (read-only)."""
    hashes: list[tuple[str, str, int]] = []
    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                dhash = compute_dhash(img_path)
                hashes.append((split, str(img_path), dhash))
            except Exception:
                continue

    findings: list[dict[str, Any]] = []
    for i in range(len(hashes)):
        split_a, path_a, hash_a = hashes[i]
        for j in range(i + 1, len(hashes)):
            split_b, path_b, hash_b = hashes[j]
            distance = (hash_a ^ hash_b).bit_count()
            if distance <= threshold:
                findings.append(
                    {
                        "split_a": split_a,
                        "image_a": path_a,
                        "split_b": split_b,
                        "image_b": path_b,
                        "hamming_distance": distance,
                    }
                )
    return findings


def parse_yolo_bbox_line(
    line: str,
    class_map: Mapping[int, int] | None = None,
) -> tuple[tuple[int, float, float, float, float] | None, str | None]:
    """Parse and validate a single YOLO bounding-box annotation line."""
    stripped = line.strip()
    if not stripped:
        return None, "empty_line"

    values = stripped.split()
    if len(values) != 5:
        return None, f"expected 5 tokens, got {len(values)}"

    try:
        raw_class_id = int(values[0])
        cx, cy, w, h = (float(v) for v in values[1:])
    except ValueError:
        return None, "non_numeric_values"

    if class_map is not None:
        if raw_class_id not in class_map:
            return None, f"unmapped_source_class_id:{raw_class_id}"
        mapped_class_id = class_map[raw_class_id]
    else:
        mapped_class_id = raw_class_id

    if mapped_class_id not in range(len(CANONICAL_CLASSES)):
        return None, f"invalid_class_id:{mapped_class_id}"

    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None, f"center_out_of_bounds:({cx},{cy})"

    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None, f"invalid_dimensions:({w},{h})"

    return (mapped_class_id, cx, cy, w, h), None


def validate_label_file(
    path: Path,
    class_map: Mapping[int, int] | None = None,
) -> tuple[bool, list[str], list[tuple[int, float, float, float, float]]]:
    """Validate a YOLO label file. Empty .txt files are valid negative images."""
    if not path.is_file():
        return False, ["missing_label_file"], []

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    non_empty_lines = [ln for ln in raw_lines if ln.strip()]
    if not non_empty_lines:
        return True, [], []

    reasons: list[str] = []
    boxes: list[tuple[int, float, float, float, float]] = []
    for line_no, line in enumerate(non_empty_lines, start=1):
        parsed, error = parse_yolo_bbox_line(line, class_map=class_map)
        if error is not None or parsed is None:
            reasons.append(f"line {line_no}: {error}")
        else:
            boxes.append(parsed)

    return len(reasons) == 0, reasons, boxes


def convert_polygon_or_bbox_lines(
    src_label: Path,
    target_class_id: int = PLASTIC_CLASS_ID,
) -> tuple[bool, list[str], list[str]]:
    """Convert polygon or bbox YOLO lines into canonical bbox lines.

    Returns (is_valid, bbox_lines, errors). Empty label files are valid negative images.
    """
    if not src_label.is_file():
        return False, [], ["missing_label_file"]

    raw_lines = [
        ln.strip()
        for ln in src_label.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        return True, [], []

    bbox_lines: list[str] = []
    errors: list[str] = []
    for line_no, line in enumerate(raw_lines, start=1):
        values = line.split()
        if len(values) < 5:
            errors.append(f"line {line_no}: too_few_tokens")
            continue
        try:
            int(values[0])
            coords = [float(v) for v in values[1:]]
        except ValueError:
            errors.append(f"line {line_no}: non_numeric_values")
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
            errors.append(f"line {line_no}: unsupported_coordinate_count:{len(coords)}")
            continue

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            errors.append(f"line {line_no}: center_out_of_bounds")
            continue
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"line {line_no}: non_positive_or_oversized_dimensions")
            continue

        bbox_lines.append(f"{target_class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    if errors:
        return False, [], errors
    return True, bbox_lines, []


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _split_deterministically(
    items: list[Any],
    seed: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, list[Any]]:
    """Split items deterministically into train, val, and test."""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    if total == 0:
        return {"train": [], "val": [], "test": []}

    test_count = round(total * test_ratio) if test_ratio > 0 else 0
    val_count = round(total * val_ratio) if val_ratio > 0 else 0
    if total >= 3:
        if test_ratio > 0 and test_count == 0:
            test_count = 1
        if val_ratio > 0 and val_count == 0:
            val_count = 1
    while test_count + val_count >= total and total > 1:
        if test_count > 1:
            test_count -= 1
        elif val_count > 1:
            val_count -= 1
        else:
            break

    test_items = shuffled[:test_count]
    val_items = shuffled[test_count : test_count + val_count]
    train_items = shuffled[test_count + val_count :]
    return {"train": train_items, "val": val_items, "test": test_items}


def _collect_flat_yolo_source(
    source_dir: Path,
    seed: int,
) -> tuple[dict[str, list[tuple[Path, list[str]]]], list[LabelIssue]]:
    """Collect flat image/.txt pairs and split into train/val/test."""
    valid_items: list[tuple[Path, list[str]]] = []
    issues: list[LabelIssue] = []

    for image_path in sorted(source_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        readable, img_err = is_image_readable(image_path)
        if not readable:
            issues.append(LabelIssue(str(image_path), img_err or "unreadable_image"))
            continue
        label_path = image_path.with_suffix(".txt")
        is_valid, reasons, boxes = validate_label_file(label_path)
        if not is_valid:
            issues.append(LabelIssue(str(label_path), "; ".join(reasons)))
            continue
        formatted = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
        valid_items.append((image_path, formatted))

    splits = _split_deterministically(valid_items, seed=seed, val_ratio=0.15, test_ratio=0.15)
    return splits, issues


def _collect_roboflow_source(
    source_dir: Path,
    seed: int,
    convert_to_plastic: bool = False,
    class_map: Mapping[int, int] | None = None,
) -> tuple[dict[str, list[tuple[Path, list[str]]]], list[LabelIssue], str]:
    """Collect Roboflow-style splits while keeping test strictly separated from train."""
    split_aliases = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    collected: dict[str, list[tuple[Path, list[str]]]] = {"train": [], "val": [], "test": []}
    issues: list[LabelIssue] = []

    for folder_name, target_split in split_aliases.items():
        img_dir = source_dir / folder_name / "images"
        lbl_dir = source_dir / folder_name / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue

        for image_path in sorted(img_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            readable, img_err = is_image_readable(image_path)
            if not readable:
                issues.append(LabelIssue(str(image_path), img_err or "unreadable_image"))
                continue
            label_path = lbl_dir / f"{image_path.stem}.txt"
            if convert_to_plastic:
                is_valid, lines, errors = convert_polygon_or_bbox_lines(
                    label_path, target_class_id=PLASTIC_CLASS_ID
                )
                if not is_valid:
                    issues.append(LabelIssue(str(label_path), "; ".join(errors)))
                    continue
                collected[target_split].append((image_path, lines))
            else:
                is_valid, reasons, boxes = validate_label_file(label_path, class_map=class_map)
                if not is_valid:
                    issues.append(LabelIssue(str(label_path), "; ".join(reasons)))
                    continue
                formatted = [
                    f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes
                ]
                collected[target_split].append((image_path, formatted))

    split_note = "preserved existing train/valid/test splits"
    if not collected["test"] and collected["train"]:
        resplit = _split_deterministically(
            collected["train"], seed=seed, val_ratio=0.0, test_ratio=0.15
        )
        collected["train"] = resplit["train"]
        collected["test"] = resplit["test"]
        split_note = "no source test split; held out 15% of train deterministically for test"

    return collected, issues, split_note


def _promote_staging_directory(staging_dir: Path, output_dir: Path, timestamp: str) -> Path | None:
    """Safely promote staging_dir to output_dir, backing up any existing output_dir."""
    backup_dir: Path | None = None
    if output_dir.exists():
        backup_dir = output_dir.parent / f"{output_dir.name}_backup_{timestamp}"
        logger.info("Backing up existing dataset %s -> %s", output_dir, backup_dir)
        shutil.move(str(output_dir), str(backup_dir))

    try:
        logger.info("Promoting staging dataset %s -> %s", staging_dir, output_dir)
        shutil.move(str(staging_dir), str(output_dir))
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not output_dir.exists():
            logger.error("Promotion failed; restoring backup %s -> %s", backup_dir, output_dir)
            shutil.move(str(backup_dir), str(output_dir))
        raise

    return backup_dir


def prepare_combined_dataset(
    assets_dir: Path = PROJECT_ROOT / "assets",
    output_dir: Path = DEFAULT_COMBINED_DATASET_DIR,
    seed: int = DEFAULT_SEED,
    clean: bool = True,
) -> dict[str, Any]:
    """Prepare a clean, deterministic, leak-free combined YOLO dataset transactionally."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}_staging_{timestamp}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    logger.info("Preparing combined dataset in staging directory: %s", staging_dir)
    for split in SPLITS:
        (staging_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (staging_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    sources_plan: list[tuple[str, dict[str, list[tuple[Path, list[str]]]], str]] = []
    all_issues: list[LabelIssue] = []

    yolo_imgs_dir = assets_dir / "YOLO_imgs"
    if yolo_imgs_dir.is_dir():
        splits, issues = _collect_flat_yolo_source(yolo_imgs_dir, seed=seed)
        sources_plan.append(("yolo_imgs", splits, "deterministic 70/15/15 train/val/test split"))
        all_issues.extend(issues)

    aluminium_dir = assets_dir / "aluminium_yolo"
    if aluminium_dir.is_dir():
        splits, issues, note = _collect_roboflow_source(
            aluminium_dir,
            seed=seed,
            convert_to_plastic=False,
            class_map={idx: idx for idx in range(len(CANONICAL_CLASSES))},
        )
        sources_plan.append(("aluminium_yolo", splits, note))
        all_issues.extend(issues)

    pet_dir = assets_dir / "pet_yolo"
    if pet_dir.is_dir():
        splits, issues, note = _collect_roboflow_source(
            pet_dir,
            seed=seed,
            convert_to_plastic=True,
        )
        sources_plan.append(("pet_yolo", splits, f"{note}; polygon/bbox remapped to class 3 (plastic)"))
        all_issues.extend(issues)

    if not sources_plan:
        raise FileNotFoundError(
            f"No supported YOLO source directories found under {assets_dir}. "
            "Expected one or more of: YOLO_imgs, aluminium_yolo, pet_yolo."
        )

    seen_hashes: dict[str, tuple[str, str]] = {}
    duplicates_skipped: list[dict[str, str]] = []
    manifest_records: list[dict[str, Any]] = []
    source_summaries: dict[str, Any] = {
        source_name: {
            "split_policy": split_note,
            "counts": {split: 0 for split in SPLITS},
            "negative_counts": {split: 0 for split in SPLITS},
        }
        for source_name, _, split_note in sources_plan
    }

    for split in ("test", "val", "train"):
        for source_name, split_map, split_note in sources_plan:
            for idx, (src_image, label_lines) in enumerate(split_map[split]):
                img_hash = compute_sha256(src_image)
                if img_hash in seen_hashes:
                    existing_split, existing_path = seen_hashes[img_hash]
                    duplicates_skipped.append(
                        {
                            "source_image": str(src_image),
                            "attempted_split": split,
                            "duplicate_of_split": existing_split,
                            "duplicate_of_image": existing_path,
                            "sha256": img_hash,
                        }
                    )
                    continue

                seen_hashes[img_hash] = (split, str(src_image))
                dst_stem = f"{source_name}_{idx:05d}_{src_image.stem}"
                dst_image = staging_dir / "images" / split / f"{dst_stem}{src_image.suffix.lower()}"
                dst_label = staging_dir / "labels" / split / f"{dst_stem}.txt"

                _link_or_copy(src_image, dst_image)
                label_content = "\n".join(label_lines) + "\n" if label_lines else ""
                dst_label.write_text(label_content, encoding="utf-8")

                class_ids = sorted({int(line.split()[0]) for line in label_lines})
                source_summaries[source_name]["counts"][split] += 1
                if not label_lines:
                    source_summaries[source_name]["negative_counts"][split] += 1

                manifest_records.append(
                    {
                        "source": source_name,
                        "source_image": src_image.as_posix(),
                        "destination_split": split,
                        "destination_image": dst_image.relative_to(staging_dir).as_posix(),
                        "sha256": img_hash,
                        "class_ids": class_ids,
                        "is_negative": len(label_lines) == 0,
                        "transformation": split_note,
                    }
                )

    manifest = {
        "seed": seed,
        "timestamp_utc": timestamp,
        "canonical_classes": list(CANONICAL_CLASSES),
        "sources": source_summaries,
        "duplicates_skipped_count": len(duplicates_skipped),
        "duplicates_skipped": duplicates_skipped,
        "invalid_labels_count": len(all_issues),
        "invalid_labels": [asdict(issue) for issue in all_issues],
        "records": manifest_records,
    }
    (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("Validating staged dataset before promotion: %s", staging_dir)
    report = validate_prepared_dataset(staging_dir)
    if not report.is_valid:
        raise ValueError(
            f"Staged dataset validation failed; active dataset at '{output_dir}' was not modified. "
            f"Staging directory preserved for inspection at '{staging_dir}'. "
            f"Issues: {json.dumps(report.to_dict(), indent=2)}"
        )

    backup_dir = _promote_staging_directory(staging_dir, output_dir, timestamp) if clean or not output_dir.exists() else None
    if backup_dir is not None:
        manifest["previous_backup_dir"] = str(backup_dir)
    return manifest


def validate_prepared_dataset(
    dataset_dir: Path = DEFAULT_COMBINED_DATASET_DIR,
    check_near_duplicates: bool = False,
    near_dup_threshold: int = 6,
) -> ValidationReport:
    """Validate a prepared YOLO dataset for label integrity, readability, and split disjointness."""
    issues: list[LabelIssue] = []
    warnings: list[str] = []
    split_image_counts: dict[str, int] = {split: 0 for split in SPLITS}
    split_negative_counts: dict[str, int] = {split: 0 for split in SPLITS}
    split_class_counts: dict[str, dict[str, int]] = {
        split: {name: 0 for name in CANONICAL_CLASSES} for split in SPLITS
    }
    seen_hashes: dict[str, tuple[str, str]] = {}
    cross_split_duplicates: list[dict[str, str]] = []

    if not dataset_dir.is_dir():
        issues.append(LabelIssue(str(dataset_dir), "dataset_directory_missing"))
        return ValidationReport(
            dataset_dir=str(dataset_dir),
            is_valid=False,
            split_image_counts=split_image_counts,
            split_negative_counts=split_negative_counts,
            split_class_counts=split_class_counts,
            issues=issues,
        )

    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            issues.append(LabelIssue(str(dataset_dir / split), f"missing_split_directories:{split}"))
            continue

        images = [
            p for p in sorted(img_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        image_stems = {p.stem for p in images}
        split_image_counts[split] = len(images)

        for lbl_path in sorted(lbl_dir.iterdir()):
            if lbl_path.is_file() and lbl_path.suffix.lower() == ".txt":
                if lbl_path.stem not in image_stems:
                    issues.append(LabelIssue(str(lbl_path), f"orphan_label:{split}"))

        for img_path in images:
            readable, img_err = is_image_readable(img_path)
            if not readable:
                issues.append(LabelIssue(str(img_path), img_err or "unreadable_image"))
                continue

            img_hash = compute_sha256(img_path)
            if img_hash in seen_hashes:
                prev_split, prev_path = seen_hashes[img_hash]
                if prev_split != split:
                    cross_split_duplicates.append(
                        {
                            "split_a": prev_split,
                            "image_a": prev_path,
                            "split_b": split,
                            "image_b": str(img_path),
                            "sha256": img_hash,
                        }
                    )
            else:
                seen_hashes[img_hash] = (split, str(img_path))

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            is_valid, reasons, boxes = validate_label_file(lbl_path)
            if not is_valid:
                issues.append(LabelIssue(str(lbl_path), "; ".join(reasons)))
                continue

            if not boxes:
                split_negative_counts[split] += 1
            else:
                for cid, _, _, _, _ in boxes:
                    split_class_counts[split][CANONICAL_CLASSES[cid]] += 1

    class_distribution_pct: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        counts = split_class_counts[split]
        total_boxes = sum(counts.values())
        class_distribution_pct[split] = {
            name: round((count / total_boxes) * 100.0, 2) if total_boxes > 0 else 0.0
            for name, count in counts.items()
        }
        if split_image_counts[split] > 0:
            zero_classes = [name for name, count in counts.items() if count == 0]
            if zero_classes:
                warnings.append(f"Split '{split}' has 0 boxes for classes: {zero_classes}")
            non_zero = [count for count in counts.values() if count > 0]
            if len(non_zero) >= 2 and max(non_zero) / min(non_zero) > IMBALANCE_RATIO_WARNING_THRESHOLD:
                warnings.append(
                    f"Split '{split}' has class imbalance ratio > {IMBALANCE_RATIO_WARNING_THRESHOLD}: {counts}"
                )

    if split_image_counts["train"] == 0 or split_image_counts["val"] == 0:
        issues.append(LabelIssue(str(dataset_dir), "train_or_val_split_empty"))
    if split_image_counts["test"] == 0:
        issues.append(LabelIssue(str(dataset_dir), "test_split_empty"))

    near_dups = (
        find_near_duplicates(dataset_dir, threshold=near_dup_threshold)
        if check_near_duplicates
        else []
    )

    is_valid = len(issues) == 0 and len(cross_split_duplicates) == 0
    return ValidationReport(
        dataset_dir=str(dataset_dir),
        is_valid=is_valid,
        split_image_counts=split_image_counts,
        split_negative_counts=split_negative_counts,
        split_class_counts=split_class_counts,
        class_distribution_pct=class_distribution_pct,
        warnings=warnings,
        issues=issues,
        cross_split_duplicates=cross_split_duplicates,
        near_duplicates=near_dups,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Prepare and validate the combined four-class YOLO dataset."
    )
    parser.add_argument("--assets-dir", type=Path, default=PROJECT_ROOT / "assets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_COMBINED_DATASET_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing prepared dataset without modifying files.",
    )
    parser.add_argument(
        "--check-near-duplicates",
        action="store_true",
        help="Run optional perceptual hash (dHash) near-duplicate audit.",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=int,
        default=6,
        help="Maximum Hamming distance (0-64) to flag near-duplicate images.",
    )
    args = parser.parse_args(argv)

    if not args.validate_only:
        manifest = prepare_combined_dataset(
            assets_dir=args.assets_dir,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        print(f"Prepared combined dataset at: {args.output_dir}")
        print(f"Duplicates skipped: {manifest['duplicates_skipped_count']}")
        print(f"Invalid source labels/images skipped: {manifest['invalid_labels_count']}")

    report = validate_prepared_dataset(
        args.output_dir,
        check_near_duplicates=args.check_near_duplicates,
        near_dup_threshold=args.near_dup_threshold,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
