"""
Augmentation Utilities
=======================
Optional: manually augment a small dataset using Albumentations
before training. YOLOv8 does online augmentation during training
automatically, but this is useful when you have fewer than ~200 images
per class and want to expand the dataset on disk.

Usage:
    python scripts/augment_dataset.py --input dataset/images/train \
                                       --labels dataset/labels/train \
                                       --output dataset/augmented \
                                       --copies 3
"""

import cv2
import numpy as np
import albumentations as A
import os
import argparse
from pathlib import Path


def get_augmentation_pipeline(task: str = "detect") -> A.Compose:
    """
    Returns an Albumentations pipeline for detection or segmentation.

    For detection:  uses BboxParams to transform bounding boxes.
    For segmentation: uses KeypointParams (handle polygons separately).
    """
    transforms = [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
        A.GaussNoise(p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.RandomScale(scale_limit=0.2, p=0.4),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.ToGray(p=0.05),
    ]

    if task == "detect":
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=0.3,
            )
        )
    else:
        # For segmentation, apply transforms image-only; handle polygons manually
        return A.Compose(transforms)


def read_yolo_labels(label_path: str):
    """Read YOLO detection label file. Returns list of (class_id, cx, cy, w, h)."""
    labels = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            labels.append((int(parts[0]), float(parts[1]), float(parts[2]),
                            float(parts[3]), float(parts[4])))
    return labels


def write_yolo_labels(label_path: str, labels):
    """Write YOLO detection labels to file."""
    with open(label_path, "w") as f:
        for cls_id, cx, cy, w, h in labels:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def augment_detection_dataset(images_dir: str, labels_dir: str,
                               output_img_dir: str, output_lbl_dir: str,
                               copies: int = 3):
    """
    Augment a YOLO detection dataset and save augmented copies.

    Args:
        images_dir:     Source images directory.
        labels_dir:     Source YOLO labels directory.
        output_img_dir: Where to save augmented images.
        output_lbl_dir: Where to save augmented labels.
        copies:         Number of augmented versions per image.
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    out_img     = Path(output_img_dir)
    out_lbl     = Path(output_lbl_dir)
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    transform = get_augmentation_pipeline("detect")
    image_files = sorted(images_path.glob("*.jpg")) + sorted(images_path.glob("*.png"))

    augmented = 0
    skipped   = 0

    for img_path in image_files:
        lbl_path = labels_path / (img_path.stem + ".txt")
        if not lbl_path.exists():
            skipped += 1
            continue

        image  = cv2.imread(str(img_path))
        labels = read_yolo_labels(str(lbl_path))

        if not labels:
            skipped += 1
            continue

        class_labels = [l[0] for l in labels]
        bboxes       = [(l[1], l[2], l[3], l[4]) for l in labels]  # cx, cy, w, h

        for i in range(copies):
            try:
                aug = transform(
                    image=image,
                    bboxes=bboxes,
                    class_labels=class_labels,
                )
                aug_img    = aug["image"]
                aug_bboxes = aug["bboxes"]
                aug_cls    = aug["class_labels"]

                if not aug_bboxes:
                    continue  # All boxes were cropped out

                stem    = f"{img_path.stem}_aug{i}"
                out_img_path = out_img / f"{stem}.jpg"
                out_lbl_path = out_lbl / f"{stem}.txt"

                cv2.imwrite(str(out_img_path), aug_img)
                write_yolo_labels(
                    str(out_lbl_path),
                    [(cls, cx, cy, w, h) for cls, (cx, cy, w, h)
                     in zip(aug_cls, aug_bboxes)]
                )
                augmented += 1

            except Exception as e:
                print(f"[WARN] Augmentation failed for {img_path.name}: {e}")

    print(f"\n[DONE] Augmentation complete.")
    print(f"       Augmented images: {augmented}")
    print(f"       Skipped (no label): {skipped}")
    print(f"       Output: {out_img}  /  {out_lbl}")


def main():
    parser = argparse.ArgumentParser(description="Augment YOLO dataset")
    parser.add_argument("--input",   default="dataset/images/train")
    parser.add_argument("--labels",  default="dataset/labels/train")
    parser.add_argument("--output",  default="dataset/augmented/images")
    parser.add_argument("--out_lbl", default="dataset/augmented/labels")
    parser.add_argument("--copies",  type=int, default=3,
                        help="Augmented copies per image")
    args = parser.parse_args()

    augment_detection_dataset(
        args.input, args.labels, args.output, args.out_lbl, args.copies
    )


if __name__ == "__main__":
    main()
