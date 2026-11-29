"""Read-only dataset inspection for class-folder datasets and exported manifests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
EXCLUDED = {"train", "training", "val", "valid", "validation", "test", "testing", "images", "image", "data", "dataset"}


def find_dataset_root(data_dir: Path) -> Path | None:
    candidates = [data_dir, *[p for p in data_dir.iterdir() if p.is_dir() and p.name != "__pycache__"]] if data_dir.exists() else []
    # Prefer a real split/manifest root before considering a plain class-folder layout.
    for candidate in candidates:
        if any((candidate / split).is_dir() for split in ("train", "training", "Train", "valid", "val", "test")):
            return candidate
        if (candidate / "labels.csv").is_file() or (candidate / "annotations" / "labels.csv").is_file():
            return candidate
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        class_directories = [p for p in candidate.iterdir() if p.is_dir() and p.name.lower() not in EXCLUDED]
        image_classes = [p for p in class_directories if any(f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES for f in p.rglob("*"))]
        if len(image_classes) >= 2:
            return candidate
    return None


def _count_classes(folder: Path) -> dict[str, int]:
    return {directory.name: sum(1 for file in directory.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)
            for directory in sorted(folder.iterdir()) if directory.is_dir() and directory.name.lower() not in EXCLUDED}


def inspect_dataset(data_dir: Path) -> dict[str, Any]:
    root = find_dataset_root(data_dir)
    if root is None:
        return {"available": False, "root": None, "total_images": 0, "classes": [], "splits": [], "license_note": "Dataset files are not included; see the setup guide before downloading third-party data."}
    split_map = {"train": ("train", "training", "Train"), "validation": ("valid", "val", "validation", "Valid", "Validation"), "test": ("test", "testing", "Test")}
    split_counts: dict[str, dict[str, int]] = {}
    for name, options in split_map.items():
        directory = next((root / option for option in options if (root / option).is_dir()), None)
        if directory:
            split_counts[name] = _count_classes(directory)
    if not split_counts:
        manifest = next((path for path in (root / "labels.csv", root / "annotations" / "labels.csv") if path.is_file()), None)
        if manifest:
            frame = pd.read_csv(manifest)
            label_col = next((column for column in ("class_label", "label", "class", "disease") if column in frame.columns), None)
            if label_col:
                split_counts["all"] = {str(k): int(v) for k, v in frame[label_col].value_counts().sort_index().items()}
    if not split_counts:
        split_counts["all"] = _count_classes(root)
    names = sorted({label for counts in split_counts.values() for label in counts})
    return {"available": bool(names), "root": str(root), "total_images": sum(sum(counts.values()) for counts in split_counts.values()),
            "classes": [{"name": name, **{key: split_counts.get(key, {}).get(name, 0) for key in split_counts}} for name in names],
            "splits": [{"name": name, "images": sum(counts.values()), "class_count": len(counts)} for name, counts in split_counts.items()],
            "license_note": "Confirm source dataset license, attribution, and any non-commercial restrictions before use or redistribution."}
