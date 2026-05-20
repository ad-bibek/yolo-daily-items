"""
Script 04 — Train YOLOv8 Segmentation Model
=============================================
Trains a YOLOv8-seg instance segmentation model on your custom dataset.
Segmentation output: bounding boxes + polygon masks per instance.

Label format for segmentation differs from detection:
    Detection:    <class> <cx> <cy> <w> <h>
    Segmentation: <class> <x1> <y1> <x2> <y2> ... <xN> <yN>  (polygon vertices)

Annotation tools that export YOLO segmentation format:
    - Roboflow (free tier available): https://roboflow.com
    - CVAT:      https://cvat.org
    - LabelMe → convert with labelme2yolo

Usage:
    python scripts/04_train_segmentation.py
    python scripts/04_train_segmentation.py --model yolov8s-seg.pt --epochs 100
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train_segmentation(
    model_name: str = "yolov8n-seg.pt",
    data_yaml: str = "data_segmentation.yaml",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    project: str = "runs/segment",
    name: str = "exp",
    resume: bool = False,
    patience: int = 20,
):
    """
    Train a YOLOv8 instance segmentation model.

    Segmentation-specific notes:
    - Loss has two components: box_loss + seg_loss
    - Training is ~20-30% slower than detection due to mask branch
    - You need polygon-annotated labels (not just bounding boxes)
    - Minimum ~200 annotated instances per class recommended
    """
    print(f"[INFO] Loading segmentation model: {model_name}")
    print(f"[INFO] Dataset config: {data_yaml}")
    print(f"[INFO] Epochs: {epochs}  |  Batch: {batch}  |  ImgSz: {imgsz}")
    print()

    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        resume=resume,
        patience=patience,
        task="segment",   # Explicitly set task

        # Augmentation
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,

        # Segmentation loss weights
        box=7.5,          # Box regression loss gain
        cls=0.5,          # Classification loss gain
        dfl=1.5,          # Distribution focal loss gain

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,

        # Output
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        mask_ratio=4,     # Mask downsampling ratio (4 = 160x160 masks at imgsz=640)
    )

    best_weights = Path(project) / name / "weights" / "best.pt"
    print(f"\n[DONE] Segmentation training complete!")
    print(f"       Best weights: {best_weights}")
    print(f"       To evaluate:  python scripts/05_evaluate.py --model {best_weights} --task segment")
    print(f"       To infer:     python scripts/06_inference.py --model {best_weights} --source your_image.jpg --task segment")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Segmentation")
    parser.add_argument("--model",   default="yolov8n-seg.pt",        help="Base model")
    parser.add_argument("--data",    default="data_segmentation.yaml", help="Data YAML")
    parser.add_argument("--epochs",  type=int, default=50)
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--device",  default="0",                      help="'0' or 'cpu'")
    parser.add_argument("--name",    default="segmentation_exp1")
    parser.add_argument("--resume",  action="store_true")
    args = parser.parse_args()

    train_segmentation(
        model_name=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        name=args.name,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
