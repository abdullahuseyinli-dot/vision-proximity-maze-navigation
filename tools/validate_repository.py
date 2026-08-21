#!/usr/bin/env python3
"""Validate the public navigation artifacts without ML framework imports."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "LICENSE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "checkpoints/keras/best.keras",
    "checkpoints/keras/labelmap.json",
    "checkpoints/keras/normalization.json",
    "checkpoints/pytorch/best.pt",
    "checkpoints/pytorch/labelmap.json",
    "checkpoints/pytorch/normalization.json",
    "artifacts/metrics/keras/metrics.json",
    "artifacts/metrics/keras/confusion_matrix.csv",
    "artifacts/metrics/pytorch/metrics.json",
    "artifacts/metrics/pytorch/confusion_matrix.csv",
    "artifacts/media/demo_keras_policy.mp4",
    "artifacts/media/demo_temporal_pytorch_policy.mp4",
)

EXPECTED = {
    "keras": {
        "sample_key": "num_samples",
        "samples": 4716,
        "accuracy": 0.9798558100084818,
        "macro_f1": 0.9799010528327186,
    },
    "pytorch": {
        "sample_key": "num_sequences",
        "samples": 20457,
        "accuracy": 0.9882680744977269,
        "macro_f1": 0.9881770116138112,
        "ece": 0.03548195173053114,
    },
}

README_VALUES = ("4,716", "0.9799", "20,457", "0.9883", "0.9882", "0.0355")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"validation failed: {message}")


def read_confusion_matrix(relative: str) -> tuple[int, int]:
    with (ROOT / relative).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    require(rows[0][1:] == ["forward", "left", "right"], f"unexpected labels in {relative}")
    matrix = [[int(value) for value in row[1:]] for row in rows[1:]]
    require([row[0] for row in rows[1:]] == ["forward", "left", "right"], f"unexpected rows in {relative}")
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(3))
    return correct, total


def validate_metrics(family: str) -> None:
    expected = EXPECTED[family]
    metrics_path = ROOT / f"artifacts/metrics/{family}/metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    samples = int(metrics[expected["sample_key"]])
    accuracy = float(metrics["overall_accuracy"])
    macro_f1 = float(metrics["class_report"]["macro avg"]["f1-score"])

    require(samples == expected["samples"], f"{family} sample count changed")
    require(math.isclose(accuracy, expected["accuracy"], rel_tol=0.0, abs_tol=1e-15), f"{family} accuracy changed")
    require(math.isclose(macro_f1, expected["macro_f1"], rel_tol=0.0, abs_tol=1e-15), f"{family} macro-F1 changed")

    correct, total = read_confusion_matrix(f"artifacts/metrics/{family}/confusion_matrix.csv")
    require(total == samples, f"{family} confusion-matrix total changed")
    require(math.isclose(correct / total, accuracy, rel_tol=0.0, abs_tol=1e-15), f"{family} confusion matrix disagrees with JSON")

    if family == "pytorch":
        require(math.isclose(float(metrics["ece"]), expected["ece"], rel_tol=0.0, abs_tol=1e-15), "PyTorch ECE changed")


def validate_checkpoint_contract() -> None:
    expected_labels = {"forward": 0, "left": 1, "right": 2}
    for family in ("keras", "pytorch"):
        labels = json.loads((ROOT / f"checkpoints/{family}/labelmap.json").read_text(encoding="utf-8"))
        require(labels == expected_labels, f"{family} label map changed")
        checkpoint = ROOT / ("checkpoints/keras/best.keras" if family == "keras" else "checkpoints/pytorch/best.pt")
        require(checkpoint.stat().st_size > 1_000_000, f"{family} checkpoint looks incomplete")

    keras_norm = json.loads((ROOT / "checkpoints/keras/normalization.json").read_text(encoding="utf-8"))
    torch_norm = json.loads((ROOT / "checkpoints/pytorch/normalization.json").read_text(encoding="utf-8"))
    require(keras_norm["image_size"] == [128, 128], "Keras image size changed")
    require(torch_norm["image_size"] == [128, 128] and torch_norm["T"] == 8, "temporal input contract changed")


def validate_readme_and_files() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    require(not missing, f"missing required files: {', '.join(missing)}")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    require("end-to-end maze-completion rates" in readme, "offline-metric scope is missing")
    for value in README_VALUES:
        require(value in readme, f"README is missing recorded value {value}")

    for target in re.findall(r"!?(?:\[[^]]*\])\(([^)]+)\)", readme):
        target = target.strip().split(maxsplit=1)[0].strip("<>")
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        local = unquote(target.split("#", 1)[0])
        require((ROOT / local).exists(), f"broken README link: {target}")


def validate_public_sources() -> None:
    local_path_marker = "c:" + chr(92) + "users"
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.suffix.lower() not in {".md", ".py", ".m", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        require(local_path_marker not in text, f"local user path in {path.relative_to(ROOT)}")

    for relative in (
        "scripts/keras/run_single_frame_autopilot.py",
        "scripts/pytorch/run_temporal_autopilot.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        require("parents[2]" in source, f"{relative} does not resolve the repository root")
        require("checkpoints" in source, f"{relative} does not use published checkpoint defaults")


def validate_licensing() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    for marker in (
        "MIT License",
        "Copyright (c) 2026 Abdulla Huseyinli",
        "Permission is hereby granted, free of charge",
        'THE SOFTWARE IS PROVIDED "AS IS"',
    ):
        require(marker in license_text, f"LICENSE is missing: {marker}")

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for marker in (
        "keras-team/keras",
        "tensorflow/tensorflow",
        "pytorch/vision",
        "IMAGENET1K_V1",
    ):
        require(marker in notices, f"third-party notice is missing: {marker}")


def main() -> None:
    validate_readme_and_files()
    validate_metrics("keras")
    validate_metrics("pytorch")
    validate_checkpoint_contract()
    validate_public_sources()
    validate_licensing()
    print("Repository validation passed.")


if __name__ == "__main__":
    main()
