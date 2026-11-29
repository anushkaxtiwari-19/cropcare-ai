"""Download a capped, balanced PlantVillage color-image subset into backend/data/raw.

Source: https://huggingface.co/datasets/mohanty/PlantVillage
The upstream archive is about 2.18 GB. Images are extracted directly from the
archive; the full archive is not included in the project ZIP.
"""
from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "raw"
REPO_ID = "mohanty/PlantVillage"
ARCHIVE_NAME = "data.zip"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-per-class", type=int, default=200,
                        help="Maximum images extracted per class (default: 200). Use 0 for all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-existing", action="store_true",
                        help="Do not clear the output folder before extraction.")
    args = parser.parse_args()
    if args.max_per_class < 0:
        parser.error("--max-per-class must be zero or greater")

    print("Downloading PlantVillage from Hugging Face. The source archive is approximately 2.18 GB.", flush=True)
    archive = Path(hf_hub_download(repo_id=REPO_ID, filename=ARCHIVE_NAME, repo_type="dataset"))
    output = args.output_dir.expanduser().resolve()
    if output.exists() and not args.keep_existing:
        for item in output.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    with zipfile.ZipFile(archive) as zf:
        candidates: dict[str, list[str]] = {}
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            parts = Path(member).parts
            # Select original RGB images only; ignore grayscale and segmented variants.
            try:
                color_index = parts.index("color")
            except ValueError:
                continue
            if color_index + 2 >= len(parts):
                continue
            class_name = parts[color_index + 1]
            if Path(member).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            candidates.setdefault(class_name, []).append(member)

        if len(candidates) < 2:
            raise RuntimeError("Could not find PlantVillage raw/color/<class> image folders in data.zip.")

        total = 0
        for class_name in sorted(candidates):
            members = sorted(candidates[class_name])
            rng.shuffle(members)
            if args.max_per_class:
                members = members[:args.max_per_class]
            class_dir = output / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for member in members:
                destination = class_dir / Path(member).name
                if destination.exists() and args.keep_existing:
                    continue
                destination.write_bytes(zf.read(member))
                total += 1
            print(f"{class_name}: {len(members)} selected", flush=True)

    print(f"\nDataset ready: {total:,} images in {len(candidates)} classes at {output}")
    print("Next: python scripts/train.py --data-dir data/raw --epochs 8 --batch-size 24")


if __name__ == "__main__":
    main()
