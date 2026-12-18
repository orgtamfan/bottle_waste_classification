"""Tests for dataset preparation, label validation, and split separation."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.classification.classifier import validate_classifier_dataset
from src.dataset.prepare import (
    convert_polygon_or_bbox_lines,
    prepare_combined_dataset,
    validate_label_file,
    validate_prepared_dataset,
)


def _write_dummy_image(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_validate_label_file_accepts_valid_bbox(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text("0 0.5 0.5 0.4 0.6\n2 0.2 0.3 0.1 0.2\n", encoding="utf-8")
    ok, reasons, boxes = validate_label_file(lbl)
    assert ok is True
    assert reasons == []
    assert len(boxes) == 2


@pytest.mark.parametrize(
    "content,expected_reason",
    [
        ("", "empty_label_file"),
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
    lines, errors = convert_polygon_or_bbox_lines(lbl)
    assert errors == []
    assert len(lines) == 1
    assert lines[0].startswith("3 ")


def test_prepare_combined_dataset_prevents_leakage_and_is_deterministic(tmp_path: Path) -> None:
    assets = tmp_path / "assets"

    # 1. aluminium_yolo with explicit train, valid, test
    for split, content, cid in (
        ("train", b"alu-train-1", 0),
        ("train", b"alu-train-2", 0),
        ("valid", b"alu-val-1", 0),
        ("test", b"alu-test-1", 0),
    ):
        stem = content.decode()
        _write_dummy_image(assets / "aluminium_yolo" / split / "images" / f"{stem}.jpg", content)
        lbl = assets / "aluminium_yolo" / split / "labels" / f"{stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(f"{cid} 0.5 0.5 0.3 0.4\n", encoding="utf-8")

    # 2. pet_yolo without test split + one duplicate of alu-test-1
    for idx in range(7):
        _write_dummy_image(
            assets / "pet_yolo" / "train" / "images" / f"pet_{idx}.jpg",
            f"pet-train-{idx}".encode(),
        )
        lbl = assets / "pet_yolo" / "train" / "labels" / f"pet_{idx}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.2 0.2 0.6 0.2 0.6 0.7 0.2 0.7\n", encoding="utf-8")

    _write_dummy_image(assets / "pet_yolo" / "valid" / "images" / "pet_val.jpg", b"pet-val-1")
    pet_val_lbl = assets / "pet_yolo" / "valid" / "labels" / "pet_val.txt"
    pet_val_lbl.parent.mkdir(parents=True, exist_ok=True)
    pet_val_lbl.write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # Inject duplicate content into YOLO_imgs to verify cross-split deduplication
    _write_dummy_image(assets / "YOLO_imgs" / "dup_alu.jpg", b"alu-test-1")
    (assets / "YOLO_imgs" / "dup_alu.txt").write_text("0 0.5 0.5 0.3 0.4\n", encoding="utf-8")

    out1 = tmp_path / "combined_1"
    out2 = tmp_path / "combined_2"
    m1 = prepare_combined_dataset(assets_dir=assets, output_dir=out1, seed=42)
    m2 = prepare_combined_dataset(assets_dir=assets, output_dir=out2, seed=42)

    assert m1["records"] == m2["records"]
    assert m1["duplicates_skipped_count"] == 1

    # Verify aluminium_yolo test image is strictly in test, never in train
    alu_test_records = [r for r in m1["records"] if "alu-test-1" in r["source_image"]]
    assert len(alu_test_records) == 1
    assert alu_test_records[0]["destination_split"] == "test"

    report = validate_prepared_dataset(out1)
    assert report.is_valid is True
    assert report.cross_split_duplicates == []
    assert report.split_image_counts["test"] >= 2


def test_validate_prepared_dataset_detects_cross_split_duplicate(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for split in ("train", "val", "test"):
        _write_dummy_image(ds / "images" / split / "img.jpg", b"identical-bytes")
        lbl = ds / "labels" / split / "img.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_prepared_dataset(ds)
    assert report.is_valid is False
    assert len(report.cross_split_duplicates) >= 1


def test_classifier_dataset_validation_isolated_from_yolo(tmp_path: Path) -> None:
    cls_dir = tmp_path / "assets" / "classifier"
    for name in ("aluminium", "glass", "hdpe", "plastic"):
        for idx in range(5):
            _write_dummy_image(cls_dir / name / f"img_{idx}.jpg", f"{name}-{idx}".encode())

    counts = validate_classifier_dataset(cls_dir)
    assert counts == {"aluminium": 5, "glass": 5, "hdpe": 5, "plastic": 5}
