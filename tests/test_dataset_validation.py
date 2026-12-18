"""Tests for dataset preparation, label validation, integrity checks, and split separation."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.classification.classifier import validate_classifier_dataset
from src.dataset.prepare import (
    convert_polygon_or_bbox_lines,
    prepare_combined_dataset,
    validate_label_file,
    validate_prepared_dataset,
)


def _write_valid_image(path: Path, color: tuple[int, int, int] = (120, 180, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), color=color)
    img.save(path, format="PNG")


def test_validate_label_file_accepts_valid_bbox(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text("0 0.5 0.5 0.4 0.6\n2 0.2 0.3 0.1 0.2\n", encoding="utf-8")
    ok, reasons, boxes = validate_label_file(lbl)
    assert ok is True
    assert reasons == []
    assert len(boxes) == 2


def test_validate_label_file_accepts_empty_label_as_negative_image(tmp_path: Path) -> None:
    lbl = tmp_path / "negative.txt"
    lbl.write_text("", encoding="utf-8")
    ok, reasons, boxes = validate_label_file(lbl)
    assert ok is True
    assert reasons == []
    assert boxes == []


def test_validate_label_file_reports_missing_label(tmp_path: Path) -> None:
    ok, reasons, boxes = validate_label_file(tmp_path / "missing.txt")
    assert ok is False
    assert reasons == ["missing_label_file"]
    assert boxes == []


@pytest.mark.parametrize(
    "content,expected_reason",
    [
        ("0 0.5 0.5 0.4\n", "expected 5 tokens"),
        ("4 0.5 0.5 0.4 0.4\n", "invalid_class_id"),
        ("0 1.2 0.5 0.4 0.4\n", "center_out_of_bounds"),
        ("0 0.5 0.5 0.0 0.4\n", "invalid_dimensions"),
        ("abc 0.5 0.5 0.4 0.4\n", "non_numeric_values"),
    ],
)
def test_validate_label_file_rejects_invalid_labels(
    tmp_path: Path, content: str, expected_reason: str
) -> None:
    lbl = tmp_path / "bad.txt"
    lbl.write_text(content, encoding="utf-8")
    ok, reasons, _ = validate_label_file(lbl)
    assert ok is False
    assert any(expected_reason in r for r in reasons)


def test_convert_pet_polygon_maps_to_plastic_class_3(tmp_path: Path) -> None:
    lbl = tmp_path / "pet.txt"
    lbl.write_text("0 0.1 0.2 0.5 0.2 0.5 0.8 0.1 0.8\n", encoding="utf-8")
    ok, lines, errors = convert_polygon_or_bbox_lines(lbl)
    assert ok is True
    assert errors == []
    assert len(lines) == 1
    assert lines[0].startswith("3 ")


def test_prepare_combined_dataset_prevents_leakage_and_is_deterministic(tmp_path: Path) -> None:
    assets = tmp_path / "assets"

    # 1. aluminium_yolo with explicit train, valid, test
    for idx, (split, color) in enumerate(
        [
            ("train", (10, 20, 30)),
            ("train", (40, 50, 60)),
            ("valid", (70, 80, 90)),
            ("test", (100, 110, 120)),
        ]
    ):
        stem = f"alu_{split}_{idx}"
        _write_valid_image(assets / "aluminium_yolo" / split / "images" / f"{stem}.png", color=color)
        lbl = assets / "aluminium_yolo" / split / "labels" / f"{stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.3 0.4\n", encoding="utf-8")

    # 2. pet_yolo without test split
    for idx in range(7):
        _write_valid_image(
            assets / "pet_yolo" / "train" / "images" / f"pet_{idx}.png",
            color=(idx * 20, 10, 200),
        )
        lbl = assets / "pet_yolo" / "train" / "labels" / f"pet_{idx}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n", encoding="utf-8")

    _write_valid_image(assets / "pet_yolo" / "valid" / "images" / "pet_val.png", color=(210, 220, 230))
    pet_val_lbl = assets / "pet_yolo" / "valid" / "labels" / "pet_val.txt"
    pet_val_lbl.parent.mkdir(parents=True, exist_ok=True)
    pet_val_lbl.write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # Inject duplicate of alu_test_3 into YOLO_imgs to verify cross-split deduplication
    _write_valid_image(assets / "YOLO_imgs" / "dup_alu.png", color=(100, 110, 120))
    (assets / "YOLO_imgs" / "dup_alu.txt").write_text("0 0.5 0.5 0.3 0.4\n", encoding="utf-8")

    out1 = tmp_path / "combined_1"
    out2 = tmp_path / "combined_2"
    m1 = prepare_combined_dataset(assets_dir=assets, output_dir=out1, seed=42)
    m2 = prepare_combined_dataset(assets_dir=assets, output_dir=out2, seed=42)

    assert m1["records"] == m2["records"]
    assert m1["duplicates_skipped_count"] == 1

    alu_test_records = [r for r in m1["records"] if "alu_test_3" in r["source_image"]]
    assert len(alu_test_records) == 1
    assert alu_test_records[0]["destination_split"] == "test"

    report = validate_prepared_dataset(out1)
    assert report.is_valid is True
    assert report.cross_split_duplicates == []
    assert report.split_image_counts["test"] >= 2


def test_transactional_prepare_preserves_existing_dataset_on_failure(tmp_path: Path) -> None:
    output_dir = tmp_path / "combined"
    sentinel = output_dir / "sentinel.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep-me", encoding="utf-8")

    # Empty assets_dir triggers failure
    empty_assets = tmp_path / "empty_assets"
    empty_assets.mkdir()

    with pytest.raises(FileNotFoundError):
        prepare_combined_dataset(assets_dir=empty_assets, output_dir=output_dir, seed=42)

    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "keep-me"


def test_prepare_creates_backup_of_previous_output(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    for split, color in (("train", (1, 2, 3)), ("valid", (4, 5, 6)), ("test", (7, 8, 9))):
        _write_valid_image(assets / "aluminium_yolo" / split / "images" / f"{split}.png", color=color)
        lbl = assets / "aluminium_yolo" / split / "labels" / f"{split}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    output_dir = tmp_path / "combined"
    old_marker = output_dir / "old_marker.txt"
    old_marker.parent.mkdir(parents=True)
    old_marker.write_text("old", encoding="utf-8")

    manifest = prepare_combined_dataset(assets_dir=assets, output_dir=output_dir, seed=42)
    backup_dir = Path(manifest["previous_backup_dir"])
    assert backup_dir.is_dir()
    assert (backup_dir / "old_marker.txt").is_file()


def test_validate_prepared_dataset_detects_cross_split_duplicate(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for split in ("train", "val", "test"):
        _write_valid_image(ds / "images" / split / "img.png", color=(55, 66, 77))
        lbl = ds / "labels" / split / "img.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_prepared_dataset(ds)
    assert report.is_valid is False
    assert len(report.cross_split_duplicates) >= 1


def test_validate_prepared_dataset_detects_orphan_label_and_corrupt_image(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for split in ("train", "val", "test"):
        _write_valid_image(ds / "images" / split / "ok.png", color=(10 + len(split), 20, 30))
        lbl = ds / "labels" / split / "ok.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Orphan label
    (ds / "labels" / "train" / "orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # Corrupt image
    (ds / "images" / "val" / "corrupt.png").write_bytes(b"not-a-valid-image")
    (ds / "labels" / "val" / "corrupt.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_prepared_dataset(ds)
    assert report.is_valid is False
    reasons = [issue.reason for issue in report.issues]
    assert any("orphan_label:train" in r for r in reasons)
    assert any("unreadable_image" in r for r in reasons)


def test_near_duplicate_audit_reports_similar_images_without_deleting(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for split, color in (("train", (100, 100, 100)), ("val", (101, 100, 100)), ("test", (10, 200, 50))):
        _write_valid_image(ds / "images" / split / "img.png", color=color)
        lbl = ds / "labels" / split / "img.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_prepared_dataset(ds, check_near_duplicates=True, near_dup_threshold=6)
    assert report.is_valid is True
    assert len(report.near_duplicates) >= 1
    assert (ds / "images" / "val" / "img.png").is_file()


def test_classifier_dataset_validation_isolated_from_yolo(tmp_path: Path) -> None:
    cls_dir = tmp_path / "assets" / "classifier"
    for name in ("aluminium", "glass", "hdpe", "plastic"):
        for idx in range(5):
            _write_valid_image(cls_dir / name / f"img_{idx}.png", color=(idx * 30, 50, 50))

    counts = validate_classifier_dataset(cls_dir)
    assert counts == {"aluminium": 5, "glass": 5, "hdpe": 5, "plastic": 5}
