"""Train and evaluate the CropCare CNN on an explicitly provided, labeled image folder.

Accepted layouts:
  data/raw/train/<class>/*.jpg + data/raw/valid/<class>/*.jpg [+ data/raw/test/<class>/*.jpg]
  data/raw/<class>/*.jpg (a stratified validation split is created automatically)
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.datasets import IMAGE_SUFFIXES, find_dataset_root
from app.model import CHANNEL_MEAN, CHANNEL_STD, IMAGE_SIZE, LeafClassifier

SEED = 42
SPLITS = {"train": ("train", "training", "Train"), "valid": ("valid", "val", "validation", "Valid", "Validation"), "test": ("test", "testing", "Test")}


def collect(folder: Path, class_names: list[str] | None = None) -> list[tuple[Path, str]]:
    samples = []
    for class_dir in sorted(folder.iterdir()):
        if class_dir.is_dir() and class_dir.name.lower() not in {"images", "image"}:
            if class_names is not None and class_dir.name not in class_names:
                continue
            samples.extend((image, class_dir.name) for image in sorted(class_dir.rglob("*")) if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES)
    return samples


class LeafDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, str]], class_to_id: dict[str, int], augment: bool = False):
        self.samples, self.class_to_id, self.augment = samples, class_to_id, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
        if self.augment and random.random() < 0.3:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        pixels = (pixels - np.asarray(CHANNEL_MEAN, dtype=np.float32)) / np.asarray(CHANNEL_STD, dtype=np.float32)
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())
        return tensor, self.class_to_id[label]


def make_splits(root: Path):
    train_dir = next((root / name for name in SPLITS["train"] if (root / name).is_dir()), None)
    valid_dir = next((root / name for name in SPLITS["valid"] if (root / name).is_dir()), None)
    test_dir = next((root / name for name in SPLITS["test"] if (root / name).is_dir()), None)
    if train_dir:
        train_samples = collect(train_dir)
        classes = sorted({label for _, label in train_samples})
        if valid_dir:
            train_samples = collect(train_dir, classes)
            valid_samples = collect(valid_dir, classes)
        else:
            train_samples, valid_samples = stratified_split(train_samples)
        test_samples = collect(test_dir, classes) if test_dir else []
    else:
        samples = collect(root)
        classes = sorted({label for _, label in samples})
        train_samples, valid_samples = stratified_split(samples)
        test_samples = []
    return classes, train_samples, valid_samples, test_samples


def stratified_split(samples):
    if not samples:
        raise ValueError("No labeled image files found in the dataset.")
    paths, labels = zip(*samples)
    counts = pd.Series(labels).value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Each class needs at least two images to make a train/validation split.")
    # For tiny smoke-test datasets, reserve at least one validation item per label.
    validation_fraction = max(0.2, len(counts) / len(samples))
    train_paths, valid_paths, train_labels, valid_labels = train_test_split(
        list(paths), list(labels), test_size=validation_fraction, random_state=SEED, stratify=list(labels)
    )
    return list(zip(train_paths, train_labels)), list(zip(valid_paths, valid_labels))


def evaluate(model, loader, device, classes):
    model.eval()
    true, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predicted.extend(logits.argmax(1).cpu().numpy().tolist())
            true.extend(labels.numpy().tolist())
    label_ids = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_precision": float(precision_score(true, predicted, labels=label_ids, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(true, predicted, labels=label_ids, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(true, predicted, labels=label_ids, average="macro", zero_division=0)),
        "per_class": classification_report(true, predicted, labels=label_ids, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(true, predicted, labels=label_ids).tolist(),
        "evaluated_images": len(true),
    }


def train(data_dir: Path, model_path: Path, epochs: int = 12, batch_size: int = 24, learning_rate: float = 0.001, seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = find_dataset_root(data_dir) or data_dir
    classes, train_samples, valid_samples, test_samples = make_splits(root)
    if len(classes) < 2:
        raise ValueError(f"Need at least two labeled classes under {root}. Found {len(classes)}.")
    if not train_samples or not valid_samples:
        raise ValueError("Training and validation splits must both contain images.")
    class_to_id = {name: index for index, name in enumerate(classes)}
    workers = 0  # Portable and safe on macOS/Apple Silicon.
    train_loader = DataLoader(LeafDataset(train_samples, class_to_id, augment=True), batch_size=batch_size, shuffle=True, num_workers=workers)
    valid_loader = DataLoader(LeafDataset(valid_samples, class_to_id), batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(LeafDataset(test_samples, class_to_id), batch_size=batch_size, shuffle=False, num_workers=workers) if test_samples else None
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = LeafClassifier(len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    history = []
    print(f"Dataset: {root} | classes={len(classes)} | train={len(train_samples)} | validation={len(valid_samples)} | test={len(test_samples)} | device={device}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
        metrics = evaluate(model, valid_loader, device, classes)
        history.append({"epoch": epoch, "train_loss": round(running_loss / len(train_samples), 6), "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]})
        print(f"epoch {epoch}/{epochs} · loss {history[-1]['train_loss']:.4f} · val accuracy {metrics['accuracy']:.4f} · macro F1 {metrics['macro_f1']:.4f}", flush=True)
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    validation_metrics = evaluate(model, valid_loader, device, classes)
    test_metrics = evaluate(model, test_loader, device, classes) if test_loader else None
    model = model.cpu()
    checkpoint = {
        "model_state_dict": model.state_dict(), "class_names": classes, "image_size": IMAGE_SIZE,
        "normalization_mean": list(CHANNEL_MEAN), "normalization_std": list(CHANNEL_STD),
        "architecture": "CropCare LeafClassifier residual CNN", "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "training_summary": {"epochs": epochs, "completed_epochs": len(history), "best_validation_accuracy": best_accuracy,
                             "train_images": len(train_samples), "validation_images": len(valid_samples), "test_images": len(test_samples),
                             "class_count": len(classes), "history": history, "device": str(device), "seed": seed,
                             "dataset_root_name": root.name},
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, model_path)
    pd.DataFrame([{"class_name": name, "image_count": sum(1 for _, label in train_samples if label == name),
                   "validation_count": sum(1 for _, label in valid_samples if label == name)} for name in classes]).to_csv(model_path.parent / "class_distribution.csv", index=False)
    print(f"Saved trained model: {model_path}\nValidation accuracy: {best_accuracy:.4f}", flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "cropcare_model.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    try:
        train(args.data_dir.expanduser().resolve(), args.model_path.expanduser().resolve(), args.epochs, args.batch_size, args.learning_rate)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
