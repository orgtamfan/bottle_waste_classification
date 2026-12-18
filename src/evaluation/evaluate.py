"""Independent test-set evaluation for the four-class YOLO bottle detector."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    CANONICAL_CLASSES,
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_DATASET_YAML_PATH,
    DEFAULT_MODEL_PATH,
    PROJECT_ROOT,
    load_and_validate_class_names_json,
    load_and_validate_dataset_yaml,
    resolve_dataset_path,
    validate_class_names,
)
from src.dataset.prepare import ValidationReport, compute_sha256, validate_prepared_dataset


def verify_test_split_ready(data_yaml: Path) -> tuple[Path, ValidationReport]:
    """Verify dataset YAML, full dataset integrity, split disjointness, and non-empty test split."""
    config = load_and_validate_dataset_yaml(data_yaml)
    if "test" not in config or not config["test"]:
        raise ValueError(f"Dataset YAML must define a non-empty 'test' split: {data_yaml}")

    dataset_root = resolve_dataset_path(config, data_yaml)
    report = validate_prepared_dataset(dataset_root)
    if not report.is_valid:
        raise ValueError(
            "Dataset validation failed before evaluation; aborting.\n"
            + json.dumps(report.to_dict(), indent=2)
        )

    if report.split_image_counts.get("test", 0) <= 0:
        raise ValueError(f"Test split contains no valid images under {dataset_root}")

    return dataset_root, report


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render an evaluation report dict as Markdown."""
    overall = report["overall"]
    lines = [
        "# YOLO Test Evaluation Report",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Checkpoint:** `{report['weights']}` (SHA-256: `{report.get('weights_sha256', 'n/a')}`)",
        f"- **Dataset YAML:** `{report['data_yaml']}`",
        f"- **Manifest SHA-256:** `{report.get('manifest_sha256', 'n/a')}`",
        f"- **Image size:** {report['imgsz']}",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Precision | {overall['precision']:.4f} |",
        f"| Recall | {overall['recall']:.4f} |",
        f"| mAP@0.5 | {overall['map50']:.4f} |",
        f"| mAP@0.5:0.95 | {overall['map50_95']:.4f} |",
        "",
        "## Per-Class Metrics",
        "",
        "| Class ID | Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["per_class"]:
        lines.append(
            f"| {item['class_id']} | `{item['class_name']}` | "
            f"{item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['ap50']:.4f} | {item['ap50_95']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def evaluate_model(
    weights: Path = DEFAULT_MODEL_PATH,
    data_yaml: Path = DEFAULT_DATASET_YAML_PATH,
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    output_dir: Path = PROJECT_ROOT / "outputs" / "evaluation",
    imgsz: int = 640,
    batch: int = 16,
    conf: float = 0.001,
    model_loader: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a YOLO checkpoint on the independent test split and save reports."""
    load_and_validate_class_names_json(class_names_path)
    dataset_root, dataset_report = verify_test_split_ready(data_yaml)

    if not weights.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {weights}")

    if model_loader is None:
        from ultralytics import YOLO

        model_loader = YOLO

    model = model_loader(str(weights))
    validate_class_names(model.names, source=f"model checkpoint {weights}")

    import torch

    device: Any = 0 if torch.cuda.is_available() else "cpu"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eval_dir = output_dir / f"eval_{timestamp}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    results = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        device=device,
        project=str(eval_dir),
        name="plots",
        exist_ok=True,
        verbose=True,
    )

    box = results.box
    per_class = []
    for idx, name in enumerate(CANONICAL_CLASSES):
        p_val, r_val, ap50_val, ap_val = box.class_result(idx)
        per_class.append(
            {
                "class_id": idx,
                "class_name": name,
                "precision": float(p_val),
                "recall": float(r_val),
                "ap50": float(ap50_val),
                "ap50_95": float(ap_val),
            }
        )

    cm = getattr(results, "confusion_matrix", None)
    confusion_matrix = cm.matrix.tolist() if cm is not None and hasattr(cm, "matrix") else None

    manifest_path = dataset_root / "manifest.json"
    manifest_sha256 = compute_sha256(manifest_path) if manifest_path.is_file() else None

    report: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "weights": str(weights),
        "weights_sha256": compute_sha256(weights),
        "data_yaml": str(data_yaml),
        "dataset_root": str(dataset_root),
        "manifest_sha256": manifest_sha256,
        "dataset_validation": dataset_report.to_dict(),
        "imgsz": imgsz,
        "batch": batch,
        "conf": conf,
        "device": str(device),
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }

    (eval_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (eval_dir / "metrics.md").write_text(format_markdown_report(report), encoding="utf-8")
    print(f"Saved evaluation report to: {eval_dir}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on the test split.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_YAML_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    evaluate_model(
        weights=args.weights,
        data_yaml=args.data,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
