#!/usr/bin/env python3
"""Inventory image counts in a folder-based dataset. This script does not train a model."""
from pathlib import Path
import argparse, json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def count_images(folder):
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", help="Path to extracted dataset directory")
    args = parser.parse_args()
    root = Path(args.dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")
    report = {"root": str(root), "splits": {}, "total_images": 0}
    for split in ("train", "val", "valid", "validation", "test"):
        folder = root / split
        if folder.is_dir():
            classes = {p.name: count_images(p) for p in sorted(folder.iterdir()) if p.is_dir()}
            total = sum(classes.values())
            report["splits"][split] = {"total_images": total, "classes": classes}
            report["total_images"] += total
    if not report["splits"]:
        classes = {p.name: count_images(p) for p in sorted(root.iterdir()) if p.is_dir()}
        report["classes_at_root"] = classes
        report["total_images"] = sum(classes.values())
    print(json.dumps(report, indent=2))
    output = root / "dataset_inventory.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved inventory to: {output}")

if __name__ == "__main__":
    main()
