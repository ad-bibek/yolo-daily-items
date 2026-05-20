"""
Script 02 — Split Dataset into Train / Val / Test
===================================================
Takes a folder of annotated images + YOLO label .txt files and splits them
into train/val/test subsets with proper folder structure.

Expects your raw annotated data in:
    dataset/raw_images/*.jpg
    dataset/raw_labels/*.txt   (same filename stem as image)

Usage:
    python scripts/02_split_dataset.py
    python scripts/02_split_dataset.py --images dataset/raw_images --train 0.7 --val 0.2
"""

import os
import shutil
import random
import argparse
from pathlib import Path


def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Split annotated images into train/val/test sets.

    Args:
        images_dir: Directory containing all raw images.
        labels_dir: Directory containing YOLO .txt label files.
        output_dir: Root output directory (dataset/).
        train_ratio: Fraction of data for training.
        val_ratio:   Fraction for validation. Remainder goes to test.
        seed:        Random seed for reproducibility.
    """
    random.seed(seed)

    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    output_path = Path(output_dir)

    # Gather image files that have a corresponding label
    image_files = sorted([
        f for f in images_path.glob("*")
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ])

    paired = []
    unpaired_images = []
    for img in image_files:
        lbl = labels_path / (img.stem + ".txt")
        if lbl.exists():
            paired.append((img, lbl))
        else:
            unpaired_images.append(img.name)

    if unpaired_images:
        print(f"[WARN] {len(unpaired_images)} images have no label and will be skipped:")
        for name in unpaired_images[:5]:
            print(f"       - {name}")
        if len(unpaired_images) > 5:
            print(f"       ... and {len(unpaired_images) - 5} more")

    if not paired:
        raise ValueError("No image-label pairs found. Check your paths.")

    random.shuffle(paired)

    n = len(paired)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    n_test  = n - n_train - n_val

    splits = {
        "train": paired[:n_train],
        "val":   paired[n_train:n_train + n_val],
        "test":  paired[n_train + n_val:],
    }

    print(f"\n[INFO] Total paired samples: {n}")
    print(f"       Train: {n_train}  |  Val: {n_val}  |  Test: {n_test}")

    for split_name, pairs in splits.items():
        img_out = output_path / "images" / split_name
        lbl_out = output_path / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_src, lbl_src in pairs:
            shutil.copy2(img_src, img_out / img_src.name)
            shutil.copy2(lbl_src, lbl_out / lbl_src.name)

        print(f"  [{split_name:5s}] {len(pairs)} samples → {img_out}")

    print("\n[DONE] Dataset split complete.")
    print("       Next: edit data_detection.yaml and data_segmentation.yaml")
    print("       then run 03_train_detection.py or 04_train_segmentation.py")


def verify_dataset(dataset_dir: str):
    """Print a summary of the dataset structure."""
    base = Path(dataset_dir)
    print("\n── Dataset verification ──────────────────────")
    for split in ["train", "val", "test"]:
        imgs = list((base / "images" / split).glob("*")) if (base / "images" / split).exists() else []
        lbls = list((base / "labels" / split).glob("*.txt")) if (base / "labels" / split).exists() else []
        print(f"  {split:5s}  images: {len(imgs):4d}  labels: {len(lbls):4d}")

        # Warn on mismatch
        img_stems = {f.stem for f in imgs}
        lbl_stems = {f.stem for f in lbls}
        missing_lbl = img_stems - lbl_stems
        if missing_lbl:
            print(f"         [WARN] {len(missing_lbl)} images missing labels")
    print("──────────────────────────────────────────────\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="dataset/raw_images",
                        help="Directory with raw images")
    parser.add_argument("--labels", default="dataset/raw_labels",
                        help="Directory with YOLO .txt labels (same stem as images)")
    parser.add_argument("--output", default="dataset",
                        help="Output root (will create images/train, labels/train, etc.)")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val",   type=float, default=0.2)
    parser.add_argument("--seed",  type=int,   default=42)
    parser.add_argument("--verify", action="store_true",
                        help="Only verify existing dataset, do not split")
    args = parser.parse_args()

    if args.verify:
        verify_dataset(args.output)
    else:
        split_dataset(
            images_dir=args.images,
            labels_dir=args.labels,
            output_dir=args.output,
            train_ratio=args.train,
            val_ratio=args.val,
            seed=args.seed,
        )
        verify_dataset(args.output)


if __name__ == "__main__":
    main()
